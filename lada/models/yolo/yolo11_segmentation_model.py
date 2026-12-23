# SPDX-FileCopyrightText: Lada Authors
# SPDX-License-Identifier: AGPL-3.0

import logging
import os

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.data.augment import LetterBox
from ultralytics.engine.results import Results
from ultralytics.nn.autobackend import AutoBackend
from ultralytics.utils import DEFAULT_CFG
from ultralytics.utils import nms, ops
from ultralytics.utils.checks import check_imgsz

from lada.utils import ImageTensor
from lada.utils.torch_letterbox import PyTorchLetterBox
from lada.utils.ultralytics_utils import UltralyticsResults

logger = logging.getLogger(__name__)


def _ensure_openvino_export(model_path: str) -> str:
    """Returns path of the OpenVINO IR (.xml) for the given YOLO .pt weights, exporting it next to the weights on first use."""
    stem = os.path.splitext(os.path.basename(model_path))[0]
    export_dir = os.path.join(os.path.dirname(model_path), f"{stem}_openvino_model")
    xml_path = os.path.join(export_dir, f"{stem}.xml")
    if not os.path.isfile(xml_path):
        logger.info(f"Exporting {model_path} to OpenVINO IR (one-time)...")
        # dynamic input shape: we reshape to the actual letterboxed batch shape when compiling
        YOLO(model_path).export(format="openvino", dynamic=True, half=True, imgsz=640, batch=4)
        assert os.path.isfile(xml_path), f"OpenVINO export did not produce {xml_path}"
    return xml_path


class OpenVinoYoloBackend:
    """Runs the YOLO segmentation network with OpenVINO. Input: uint8 NCHW CPU tensor (letterboxed).
    Output mimics AutoBackend: [(preds, protos), None] as float32 CPU tensors."""

    def __init__(self, model_path: str, device: str, fp16: bool):
        import openvino as ov
        self._ov = ov
        xml_path = _ensure_openvino_export(model_path)
        from lada.utils.openvino_utils import get_core
        self.core = get_core()  # shared with the OpenVINO restorer: one GPU context
        self.model = self.core.read_model(xml_path)
        self.device = device.upper()
        if self.device.split(".")[0] not in [d.split(".")[0] for d in self.core.available_devices]:
            raise RuntimeError(f"OpenVINO device {self.device} not available, found {self.core.available_devices}")
        self.config = {"PERFORMANCE_HINT": "LATENCY", "CACHE_DIR": os.path.join(os.path.dirname(xml_path), "ov_cache")}
        if self.device.startswith("GPU"):
            self.config["INFERENCE_PRECISION_HINT"] = "f16" if fp16 else "f32"
        self.batch_size: int | None = None
        self.requests = {}
        logger.info(f"YOLO OpenVINO backend on {self.device}: {xml_path}")

    def _request(self, shape: tuple[int, int, int, int]):
        request = self.requests.get(shape)
        if request is None:
            from openvino.preprocess import PrePostProcessor
            ov = self._ov
            model = self.model.clone()
            model.reshape({model.inputs[0]: list(shape)})  # static shape: faster on GPU/required on NPU
            ppp = PrePostProcessor(model)
            ppp.input().tensor().set_element_type(ov.Type.u8)
            ppp.input().preprocess().convert_element_type(ov.Type.f32).scale(255.0)
            model = ppp.build()
            request = self.core.compile_model(model, self.device, self.config).create_infer_request()
            self.requests[shape] = request
        return request

    def __call__(self, imgs: torch.Tensor):
        n = imgs.shape[0]
        if self.batch_size is None:
            self.batch_size = n
        x = imgs.numpy()
        if n < self.batch_size:
            # pad partial (last) batch instead of compiling another static shape
            x = np.concatenate([x, np.zeros((self.batch_size - n, *x.shape[1:]), dtype=x.dtype)])
        request = self._request(tuple(x.shape))
        from lada.utils.openvino_utils import infer_lock
        with infer_lock():
            request.infer({0: np.ascontiguousarray(x)})
            preds = torch.from_numpy(np.array(request.get_output_tensor(0).data[:n]))
            protos = torch.from_numpy(np.array(request.get_output_tensor(1).data[:n]))
        return [(preds, protos), None]


class Yolo11SegmentationModel:
    def __init__(self, model_path: str, device, imgsz=640, fp16=False, **kwargs):
        yolo_model = YOLO(model_path)
        assert yolo_model.task == 'segment'
        self.stride = 32
        self.imgsz = check_imgsz(imgsz, stride=self.stride, min_dim=2)
        self.letterbox: PyTorchLetterBox|LetterBox = LetterBox(self.imgsz, auto=True, stride=self.stride)

        custom = {"conf": 0.25, "batch": 1, "save": False, "mode": "predict", "device": device, "half": fp16}
        args = {**yolo_model.overrides, **custom, **kwargs}  # highest priority args on the right
        self.args = get_cfg(DEFAULT_CFG, args)

        self.device: torch.device = torch.device(device)
        self.model = AutoBackend(
            model=yolo_model.model,
            device=self.device,
            dnn=self.args.dnn,
            data=self.args.data,
            fp16=self.args.half,
            fuse=True,
            verbose=False,
        )
        self.args.half = self.model.fp16
        self.model.eval()
        self.dtype = torch.float16 if fp16 else torch.float32

        # OpenVINO backend: default on Intel GPUs (xpu) and on the CPU (falls back to PyTorch if unavailable).
        # LADA_YOLO_BACKEND=torch|openvino overrides, LADA_YOLO_OV_DEVICE=GPU|NPU|CPU selects the OpenVINO device.
        from lada.utils.openvino_utils import backend_for, ov_device_for
        self.ov_backend: OpenVinoYoloBackend | None = None
        if backend_for(self.device.type, "LADA_YOLO_BACKEND") == "openvino":
            try:
                self.ov_backend = OpenVinoYoloBackend(model_path, ov_device_for(self.device.type, "LADA_YOLO_OV_DEVICE"), fp16)
            except Exception as e:
                logger.warning(f"OpenVINO YOLO backend unavailable, using PyTorch instead: {type(e).__name__}: {e}")
                self.ov_backend = None
        if self.ov_backend is None:
            # only the PyTorch path runs this model; with OpenVINO only its metadata (names) is used
            self.model.warmup(imgsz=(1, 3, *self.imgsz))

    def _preprocess_cpu(self, imgs: list[ImageTensor]) -> torch.Tensor:
        im = np.stack([self.letterbox(image=x.numpy()) for x in imgs])
        im = im.transpose((0, 3, 1, 2))  # BHWC to BCHW, (n, 3, h, w)
        im = np.ascontiguousarray(im)  # contiguous
        return torch.from_numpy(im)
    
    def _preprocess_gpu(self, imgs: list[ImageTensor]) -> torch.Tensor:
        return self.letterbox(torch.stack(imgs, dim=0))

    def preprocess(self, imgs: list[ImageTensor]) -> list[torch.Tensor]:
        is_cpu_input = imgs[0].device.type == 'cpu'
        if self.ov_backend is not None:
            # OpenVINO takes uint8 NCHW host memory; scaling to [0,1] is part of the compiled model
            imgs = [x.cpu() for x in imgs] if not is_cpu_input else imgs
            return self._preprocess_cpu(imgs)
        if is_cpu_input:
            return self._preprocess_cpu(imgs)
        else:
            if self.letterbox is None or imgs[0].shape[:2] != self.letterbox.original_shape:
                self.letterbox = PyTorchLetterBox(self.imgsz, imgs[0].shape[:2], stride=self.stride)
            return self._preprocess_gpu(imgs)

    def inference(self, image_batch: torch.Tensor):
        return self.model(image_batch, augment=False, visualize=False, embed=None)

    def inference_and_postprocess(self, imgs: torch.Tensor, orig_imgs: list[ImageTensor]) -> list[UltralyticsResults]:

        with torch.inference_mode():
            if self.ov_backend is not None:
                # outputs are CPU tensors, so NMS/mask post-processing runs on the CPU without device sync points;
                # img is only used for its shape there
                return self.postprocess(self.ov_backend(imgs), imgs, orig_imgs)
            input = imgs.to(device=self.device).to(dtype=self.dtype).div_(255.0)
            preds = self.inference(input)
            return self.postprocess(preds, input, orig_imgs)

    def postprocess(self, preds, img, orig_imgs: list[ImageTensor]) -> list[Results]:
        protos = preds[0][-1]
        preds = nms.non_max_suppression(
            preds[0],
            self.args.conf,
            self.args.iou,
            self.args.classes,
            self.args.agnostic_nms,
            max_det=self.args.max_det,
            nc=len(self.model.names),
            end2end=getattr(self.model, "end2end", False),
        )
        return [self.construct_result(pred, img, orig_img, proto) for pred, orig_img, proto in zip(preds, orig_imgs, protos)]

    def construct_result(self, preds: torch.tensor, img: torch.tensor, orig_img: ImageTensor, proto: torch.tensor):
        if not len(preds):  # save empty boxes
            masks = None
        else:
            masks = ops.process_mask(proto, preds[:, 6:], preds[:, :4], img.shape[2:], upsample=True)  # HWC
            preds[:, :4] = ops.scale_boxes(img.shape[2:], preds[:, :4], orig_img.shape)
        if masks is not None:
            keep = masks.sum((-2, -1)) > 0  # only keep predictions with masks
            preds, masks = preds[keep], masks[keep]
        return Results(orig_img, path='', names=self.model.names, boxes=preds[:, :6].cpu(), masks=masks)
