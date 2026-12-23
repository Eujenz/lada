"""BasicVSR++ restoration with OpenVINO.

Converting the whole network unrolls its per-frame loops into one huge graph that only accepts a fixed clip length
(and fails to compile on the GPU for 60-frame clips). Instead the network is split into small static-shape parts:

  pre    : feature extraction + bicubic 1/4 downsample           (batched over frames)
  flow   : SPyNet optical flow, both directions                  (batched over frame pairs)
  prop0/1/2_<branch>: one step of a propagation branch with 0, 1 or 2 previous frames
  propc_<branch>    : CHUNK consecutive steps of a branch in one graph (the bulk of the sequential work)
  up     : reconstruction + upsampling                           (batched over frames)

The clip loop stays in Python, so any clip length works. Output matches the PyTorch model (same math).
Separate graphs per step order instead of 0/1 flag multiplications: OpenVINO's GPU plugin (2026.4) computed wrong
results for the flag variant when only the first-order frame existed (the CPU plugin was exact).
"""
import copy
import logging
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lada.utils import ImageTensor

logger = logging.getLogger(__name__)

EXPORT_VERSION = 4
CLIP_SIZE = 256
FEAT_SIZE = CLIP_SIZE // 4
CHUNK = 8  # propagation steps per call for the sequential part
BATCH = 8  # frames per call for the batched parts (the last chunk is zero-padded; padding is discarded)
MODULES = ('backward_1', 'forward_1', 'backward_2', 'forward_2')


def _flow_warp(x, flow):
    from lada.models.basicvsrpp.mmagic.flow_warp import flow_warp
    return flow_warp(x, flow.permute(0, 2, 3, 1))


class _Pre(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.feat_extract = net.feat_extract

    def forward(self, lq):
        return self.feat_extract(lq), F.interpolate(lq, scale_factor=0.25, mode='bicubic')


class _Flow(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.spynet = net.spynet

    def forward(self, ref, supp):
        return self.spynet(ref, supp)


class _Prop(nn.Module):
    """One step of a propagation branch; order = number of previous frames (0, 1, or 2 = two or more).
    Features of the earlier branches ("others") come in as separate inputs, one per branch."""

    def __init__(self, net, name, n_others, order):
        super().__init__()
        self.align = net.deform_align[name]
        self.backbone = net.backbone[name]
        self.n_others = n_others
        self.order = order

    def forward(self, *args):
        others = list(args[len(args) - self.n_others:]) if self.n_others else []
        if self.order == 0:
            feat_current = args[0]
            return self.backbone(torch.cat([feat_current] + others + [torch.zeros_like(feat_current)], dim=1))
        if self.order == 1:
            feat_prop, feat_current, flow_n1 = args[:3]
            feat_n2 = torch.zeros_like(feat_prop)
            flow_n2 = torch.zeros_like(flow_n1)
            cond_n2 = torch.zeros_like(feat_prop)
        else:
            feat_prop, feat_n2, feat_current, flow_n1, flow_n2_raw = args[:5]
            flow_n2 = flow_n1 + _flow_warp(flow_n2_raw, flow_n1)
            cond_n2 = _flow_warp(feat_n2, flow_n2)
        cond_n1 = _flow_warp(feat_prop, flow_n1)
        cond = torch.cat([cond_n1, feat_current, cond_n2], dim=1)
        aligned = self.align(torch.cat([feat_prop, feat_n2], dim=1), cond, flow_n1, flow_n2)
        return aligned + self.backbone(torch.cat([feat_current] + others + [aligned], dim=1))


class _PropChunk(nn.Module):
    """CHUNK consecutive order-2 steps of one branch in a single graph."""

    def __init__(self, net, name, n_others):
        super().__init__()
        self.step = _Prop(net, name, n_others, 2)
        self.n_others = n_others

    def forward(self, feat_prop, feat_n2, currents, flows_n1, flow_n2_first, *others):
        outs = []
        for k in range(currents.shape[0]):
            flow_n2_raw = flow_n2_first if k == 0 else flows_n1[k - 1:k]
            feat_n2, feat_prop = feat_prop, self.step(feat_prop, feat_n2, currents[k:k + 1], flows_n1[k:k + 1], flow_n2_raw,
                                                      *[o[k:k + 1] for o in others])
            outs.append(feat_prop)
        return torch.cat(outs, dim=0)


class _Up(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, spatial, b1, f1, b2, f2, lq):
        n = self.net
        hr = n.reconstruction(torch.cat([spatial, b1, f1, b2, f2], dim=1))
        hr = n.lrelu(n.upsample1(hr))
        hr = n.lrelu(n.upsample2(hr))
        hr = n.lrelu(n.conv_hr(hr))
        return n.conv_last(hr) + lq


def _parts(net, c):
    """(name, module, example inputs) of every exported part."""
    z = lambda *s: torch.rand(*s) * 0.5
    feat = lambda b=1: z(b, c, FEAT_SIZE, FEAT_SIZE)
    flow = lambda b=1: torch.randn(b, 2, FEAT_SIZE, FEAT_SIZE)
    yield "pre", _Pre(net), (z(BATCH, 3, CLIP_SIZE, CLIP_SIZE),)
    yield "flow", _Flow(net), (z(BATCH, 3, FEAT_SIZE, FEAT_SIZE), z(BATCH, 3, FEAT_SIZE, FEAT_SIZE))
    for i, name in enumerate(MODULES):
        others = tuple(feat() for _ in range(i))
        yield f"prop0_{name}", _Prop(net, name, i, 0), (feat(),) + others
        yield f"prop1_{name}", _Prop(net, name, i, 1), (feat(), feat(), flow()) + others
        yield f"prop2_{name}", _Prop(net, name, i, 2), (feat(), feat(), feat(), flow(), flow()) + others
        yield f"propc_{name}", _PropChunk(net, name, i), (feat(), feat(), feat(CHUNK), flow(CHUNK), flow()) + tuple(feat(CHUNK) for _ in range(i))
    yield "up", _Up(net), tuple(feat(BATCH) for _ in range(5)) + (z(BATCH, 3, CLIP_SIZE, CLIP_SIZE),)


def export_dir_for(model_path: str) -> str:
    stem = os.path.splitext(os.path.basename(model_path))[0]
    return os.path.join(os.path.dirname(model_path), f"{stem}_openvino_model")


def ensure_export(model_path: str, config_path: str | None = None) -> str:
    """Exports the parts as OpenVINO IR next to the weights (one-time, ~1 min). Returns the directory.
    Exports from freshly loaded fp32 weights: the pipeline's model may already be rounded to fp16."""
    import openvino as ov
    out_dir = export_dir_for(model_path)
    marker = os.path.join(out_dir, f"export_v{EXPORT_VERSION}.ok")
    fingerprint = _weights_fingerprint(model_path, config_path)
    try:
        with open(marker, encoding="utf-8") as f:
            if f.read().strip() == fingerprint:
                return out_dir
    except OSError:
        pass
    logger.info(f"Exporting {os.path.basename(model_path)} to OpenVINO IR (one-time, about a minute)...")
    os.makedirs(out_dir, exist_ok=True)
    from lada.models.basicvsrpp.inference import load_model
    model = load_model(config_path, model_path, "cpu", fp16=False)
    net = (model.generator_ema if getattr(model, "is_use_ema", False) and model.generator_ema is not None else model.generator).eval()
    with torch.no_grad():
        for name, module, args in _parts(net, net.mid_channels):
            ovm = ov.convert_model(module, example_input=args)
            ovm.reshape({inp: ov.PartialShape(list(a.shape)) for inp, a in zip(ovm.inputs, args)})
            ov.save_model(ovm, os.path.join(out_dir, f"{name}.xml"), compress_to_fp16=False)
    with open(marker, "w", encoding="utf-8") as f:
        f.write(fingerprint)
    return out_dir


def _weights_fingerprint(model_path: str, config_path: str | None) -> str:
    """Identifies the weights (and config) an export was made from, so replaced weights trigger a new export.
    Content based (size + hash of the first and last MiB), not mtime: packaging may not preserve timestamps."""
    import hashlib
    h = hashlib.sha256()
    size = os.path.getsize(model_path)
    with open(model_path, "rb") as f:
        h.update(f.read(1 << 20))
        if size > 2 << 20:
            f.seek(-(1 << 20), os.SEEK_END)
            h.update(f.read())
    if isinstance(config_path, str) and os.path.isfile(config_path):
        with open(config_path, "rb") as f:
            h.update(f.read())
    elif config_path:
        h.update(repr(config_path).encode())
    return f"{size}:{h.hexdigest()}"


class OpenVinoBasicvsrppRestorer:
    """Drop-in replacement for BasicvsrppMosaicRestorer.restore() running on an OpenVINO device."""

    def __init__(self, model_path: str, config_path: str | None, device: torch.device, ov_device: str = "GPU", fp16: bool = True,
                 mid_channels: int = 64):
        import openvino as ov
        from openvino.preprocess import PrePostProcessor
        from lada.utils.openvino_utils import get_core, is_cpu_device
        if is_cpu_device(ov_device):
            fp16 = False  # the CPU plugin picks its own precision (bf16 where the CPU supports it); f16 I/O would only add conversions
        self.device = torch.device(device)
        self.c = mid_channels
        self.np_dtype = np.float16 if fp16 else np.float32
        self.dtype = torch.float16 if fp16 else torch.float32  # read by FrameRestorer for blending
        export_dir = ensure_export(model_path, config_path)
        core = get_core()  # shared with the OpenVINO YOLO backend: one GPU context
        config = {"PERFORMANCE_HINT": "LATENCY", "CACHE_DIR": os.path.join(export_dir, "ov_cache")}
        if not is_cpu_device(ov_device):
            config["INFERENCE_PRECISION_HINT"] = "f16" if fp16 else "f32"
        self.req = {}
        for name in ("pre", "flow", "up") + tuple(f"prop{o}_{m}" for o in ("0", "1", "2", "c") for m in MODULES):
            model = core.read_model(os.path.join(export_dir, f"{name}.xml"))
            if fp16:  # half-precision I/O: less copying, no conversion kernels around each call
                ppp = PrePostProcessor(model)
                for i in range(len(model.inputs)):
                    ppp.input(i).tensor().set_element_type(ov.Type.f16)
                for i in range(len(model.outputs)):
                    ppp.output(i).tensor().set_element_type(ov.Type.f16)
                model = ppp.build()
            self.req[name] = core.compile_model(model, ov_device, config).create_infer_request()

    def clone(self) -> "OpenVinoBasicvsrppRestorer":
        """Another restorer sharing the compiled models but with its own infer requests, for restoring clips
        concurrently from another thread (the GPU executes both; one clip alone leaves it underused)."""
        other = copy.copy(self)
        other.req = {name: req.get_compiled_model().create_infer_request() for name, req in self.req.items()}
        return other

    def _run(self, name, *inputs):
        """Inputs and outputs are copied. Zero-copy (share_inputs/share_outputs=True) made the GPU plugin wrap a new
        host pointer on nearly every call; on a 73 min video that ended in CL_OUT_OF_RESOURCES and a lost device
        after ~100k frames (~25 min), not reproducible from a fresh process near the same spot. The copies are small."""
        from lada.utils.openvino_utils import infer_lock
        zero_copy = os.environ.get("LADA_OV_ZERO_COPY") == "1"
        inputs = [np.ascontiguousarray(i) for i in inputs]
        with infer_lock():
            res = self.req[name].infer(inputs, share_inputs=zero_copy, share_outputs=zero_copy)
            return list(res.values())

    def _batched(self, name, *arrays):
        """Runs a batched part over arrays of equal length, padding the last chunk."""
        n = arrays[0].shape[0]
        outs = None
        for s in range(0, n, BATCH):
            chunk = [a[s:s + BATCH] for a in arrays]
            k = chunk[0].shape[0]
            if k < BATCH:
                chunk = [np.concatenate([a, np.zeros((BATCH - k,) + a.shape[1:], a.dtype)]) for a in chunk]
            res = self._run(name, *chunk)
            if outs is None:
                outs = [np.empty((n,) + r.shape[1:], r.dtype) for r in res]
            for o, r in zip(outs, res):
                o[s:s + k] = r[:k]
        return outs

    def restore(self, video: list[ImageTensor], max_frames=-1) -> list[ImageTensor]:
        t = len(video)
        frame_shape = video[0].shape
        if tuple(frame_shape[:2]) != (CLIP_SIZE, CLIP_SIZE):
            raise ValueError(f"OpenVINO BasicVSR++ parts are exported for {CLIP_SIZE}x{CLIP_SIZE} clips, got {tuple(frame_shape)}")
        lq = (torch.stack(video).to("cpu").permute(0, 3, 1, 2).numpy().astype(np.float32) / 255.0).astype(self.np_dtype)
        spatial, lq_down = self._batched("pre", lq)

        if t > 1:  # flows_backward[i] = flow(frame i -> i+1), flows_forward[i] = flow(frame i+1 -> i)
            a, b = lq_down[:-1], lq_down[1:]
            flows = self._batched("flow", np.concatenate([a, b]), np.concatenate([b, a]))[0]
            flows_backward, flows_forward = flows[:t - 1], flows[t - 1:]
        else:
            flows_backward = flows_forward = None

        branches = {m: np.empty((t, self.c, FEAT_SIZE, FEAT_SIZE), self.np_dtype) for m in MODULES}
        for mi, module in enumerate(MODULES):
            backward = module.startswith("backward")
            frame_idx = list(range(t))[::-1] if backward else list(range(t))
            flows = flows_backward if backward else flows_forward
            buf = branches[module]
            earlier = [branches[m] for m in MODULES[:mi]]

            # step i works on frame frame_idx[i]; its first-order flow is flows[frame_idx[i]] (backward) / flows[i - 1] (forward)
            def flow_at(k):
                j = frame_idx[k] if backward else k - 1
                return flows[j:j + 1]

            def frames(arr, lo, hi):  # rows of steps lo..hi-1 in step order (contiguous view for forward branches)
                return arr[lo:hi] if not backward else arr[t - hi:t - lo][::-1]

            i = 0
            while i < t:
                idx = frame_idx[i]
                if i >= 2 and t - i >= CHUNK:
                    res = self._run(f"propc_{module}", buf[frame_idx[i - 1]][None], buf[frame_idx[i - 2]][None],
                                    frames(spatial, i, i + CHUNK),
                                    np.concatenate([flow_at(k) for k in range(i, i + CHUNK)]), flow_at(i - 1),
                                    *[frames(e, i, i + CHUNK) for e in earlier])[0]
                    frames(buf, i, i + CHUNK)[...] = res
                    i += CHUNK
                    continue
                others = [e[idx:idx + 1] for e in earlier]
                current = spatial[idx:idx + 1]
                if i == 0:
                    res = self._run(f"prop0_{module}", current, *others)[0]
                elif i == 1:
                    res = self._run(f"prop1_{module}", buf[frame_idx[0]][None], current, flow_at(1), *others)[0]
                else:
                    res = self._run(f"prop2_{module}", buf[frame_idx[i - 1]][None], buf[frame_idx[i - 2]][None], current,
                                    flow_at(i), flow_at(i - 1), *others)[0]
                buf[idx] = res[0]
                i += 1

        hr = self._batched("up", spatial, *[branches[m] for m in MODULES], lq)[0]  # (T, 3, H, W)
        hr = np.clip(np.rint(hr.astype(np.float32) * 255.0), 0, 255).astype(np.uint8)
        result = list(torch.unbind(torch.from_numpy(hr).permute(0, 2, 3, 1).to(self.device), 0))
        assert len(result) == t and result[0].shape == frame_shape
        return result
