# Intel Arc / OpenVINO notes (unofficial fork)

This fork adds OpenVINO backends and pipeline changes that make Lada faster and more stable on Intel GPUs.
It is **not** the official Lada project. Upstream lives at https://codeberg.org/ladaapp/lada.

Most of the code in this fork was written with the help of an AI coding assistant (Claude) and then
tested and measured on real hardware. Every commit message explains what changed and contains the measurements.

## Tested setup

- Windows 11, Intel Core Ultra X7 358H with Arc B390 integrated GPU
- Python 3.13, torch 2.9.1+xpu, OpenVINO 2026.4
- Linux and discrete Arc GPUs were **not** tested

## What changed

Many changes are not Intel-specific: they run on every device (NVIDIA CUDA, Apple MPS, CPU).
Only the Intel Arc B390 was measured, so gains on other hardware are expected but unverified.

| Area | Change | Applies to |
|---|---|---|
| Quality | Short detection gaps are filled. Consecutive clips overlap and cross-fade. Crop boxes are smoothed over time. | All devices |
| Paste-back | Separable box blur instead of a 2D convolution whose kernel grows with the mosaic size. | All devices |
| Paste-back | When frames are on the CPU but the model is on a GPU, only the mosaic region is uploaded and blended on the GPU. | All GPUs (CUDA, XPU, MPS) |
| Encoding | BGR is converted straight to NV12/I420 with OpenCV before encoding. | All devices, all `nv12`/`yuv420p` encoders |
| Encoding | QSV encoders no longer lose frames or abort on irregular timestamps: DTS come from the source timestamps instead of the nominal frame duration. | Intel QSV encoders |
| Partial processing | `--only-mosaic-segments` restores only the parts with mosaics and copies the rest, `--skip-clean-videos` skips videos without mosaics. See [below](#partial-processing). | All devices (opt-in, H.264 videos) |
| Pipeline | Detection can run up to ~3 clips ahead (memory-budgeted queue). Decoded frames are passed through instead of decoding the video twice. | All devices |
| Responsiveness | `LADA_CPU_THREADS` caps decode and torch CPU threads, so the rest of the system stays usable. | All devices (opt-in) |
| Metadata | Clear errors for image-pipe files (e.g. broken HLS downloads) and for garbage frame counts from OpenCV. Fixed the name of the detector's `inference_queue`. | All devices |
| Detection masks | Cheaper uint8 mask upscaling and thresholding with OpenCV when masks are on the CPU. | CPU device and the OpenVINO backend |
| Packaging | `package_executable.ps1` ignores outdated MSVC runtimes on `PATH`. | All Windows builds |
| Restoration | BasicVSR++ runs with OpenVINO. The network is exported in small static-shape parts, and the clip loop stays in Python. Falls back to PyTorch on any error. | Intel GPUs (`xpu`) and the CPU (`cpu`, any x86 CPU), default |
| Detection | YOLO runs with OpenVINO. | Intel GPUs (`xpu`) and the CPU (`cpu`), default |
| Stability | All OpenVINO models share one `ov.Core`, and inference is serialized by a process-wide lock. Without this, long videos (1 h+) crashed with `CL_OUT_OF_RESOURCES` / `DEVICE_LOST`. | OpenVINO backends |
| PyTorch XPU | channels_last weights for BasicVSR++, `torch.xpu.empty_cache()`. | Intel GPUs with the PyTorch backend |
| Packaging | Bundle OpenVINO and the exported models in the Windows build. | Windows `--extra=intel` builds |

On the CPU the OpenVINO backends are about **20x faster** than PyTorch: PyTorch's CPU implementation of BasicVSR++'s
deformable convolution is very slow, while OpenVINO has an optimized one. `LADA_RESTORATION_BACKEND=torch` and
`LADA_YOLO_BACKEND=torch` switch back to PyTorch.

## Results (Core Ultra X7 358H with Arc B390)

| Test | Before | After |
|---|---|---|
| **CPU only** (`--device cpu`), 10 s 1080p60 clip with mosaics in every scene | 2651 s (0.23 fps) | **129 s (4.7 fps), ~20x** |
| 30 s 1080p clip, end to end | 57.1 s | ~26 s |
| 20 s 4K60 clip | 135–177 s (after the OpenVINO restoration step) | 50–64 s |
| 73 min 1080p video | crashed 3 of 3 runs | completes in ~40 min (~55 fps) |
| 8 h 720p24 video | — | completes in ~3 h (63 fps) |

The "before" column is upstream Lada with PyTorch (`xpu` for the GPU rows, `cpu` for the CPU row).
CPU output vs upstream: every frame within 49.8 dB PSNR (median 50.9 dB), i.e. visually identical.

## Partial processing

Both options are off by default and only available in the CLI.

- `--skip-clean-videos` checks a frame every 0.4 s and skips videos with mosaics in less than 0.1% of the checked frames.
  No output file is written for them. The exit code is 3 if the input is a single file.
- `--only-mosaic-segments` does the same check, cuts the video at IDR frames, restores and re-encodes the groups of pictures
  with mosaics (plus 0.5 s around them), and copies all other video packets and the audio unchanged.
  Videos without any mosaics are skipped as well.

The re-encoded parts have to be H.264 like the rest of the video:

| Selected encoder | Encoder of the restored parts |
|---|---|
| `libx264`, `h264_qsv` | The same, with your options (without B-frames) |
| Other Intel QSV encoders, e.g. the default `hevc_qsv` | `h264_qsv -preset veryslow -global_quality 20` |
| Everything else (NVIDIA NVENC, Apple VideoToolbox, AMF, AV1, ...) | `libx264 -preset medium -crf 18`, on the CPU |

The whole video is processed as usual if it is not 8-bit 4:2:0 H.264, has open GOPs or irregular packet timestamps, or if more than
90% of it would have to be restored. Mosaics shorter than 0.4 s can be missed.

A 10 min 1080p clip took 15.5 s instead of 115 s without mosaics, and 26.8 s instead of 118 s with mosaics in 1% of it (B390).
The Intel GPU and CPU paths were tested. The `libx264` fallback was tested by selecting NVENC and VideoToolbox encoders on
the B390, not on NVIDIA or Apple hardware.

## Installation

Follow the upstream install guide for your OS. The `intel` and `cpu` extras now also install `openvino`:

```shell
uv sync --extra intel   # Intel GPU
uv sync --extra cpu     # no supported GPU
```

On first use, the OpenVINO models are exported next to the weights in `model_weights/*_openvino_model/`.
This takes about a minute. The restoration export is redone automatically when the weights change.

## Environment variables

All variables are optional; the defaults are what was measured to work best on the B390.

| Variable | Default | Meaning |
|---|---|---|
| `LADA_RESTORATION_BACKEND` | `openvino` on xpu and cpu, else `torch` | Restoration backend: `openvino` or `torch` |
| `LADA_RESTORATION_OV_DEVICE` | `GPU` on xpu, `CPU` on cpu | OpenVINO device for restoration |
| `LADA_YOLO_BACKEND` | `openvino` on xpu and cpu, else `torch` | Detection backend |
| `LADA_YOLO_OV_DEVICE` | `GPU` on xpu, `CPU` on cpu | OpenVINO device for detection (`NPU` was not faster) |
| `LADA_CPU_THREADS` | unset (no cap) | Cap for decode and torch CPU threads, e.g. a quarter of your cores |
| `LADA_DETECTION_QUEUE_MB` | `2048` | Memory budget for detection look-ahead |
| `LADA_DETECTION_QUEUE_FRAMES` | — | Fixed detection queue size; overrides the budget |
| `LADA_QUEUE_MEMORY_MB` | `512` | Memory budget of the other frame restorer queues |
| `LADA_DETECTOR_QUEUE_SIZE` | `8` | Detector feeder and inference queue size |
| `LADA_RESTORATION_WORKERS` | `1` | Concurrent clip restoration workers. More than 1 crashed on long videos. |
| `LADA_MAX_DETECTION_GAP` | `4` | Frames without detection that get filled inside a scene |
| `LADA_CLIP_OVERLAP` | `8` | Frames shared and cross-faded between consecutive clips |
| `LADA_BOX_SMOOTH_SIGMA` | `12` | Crop box smoothing in frames; `0` disables |
| `LADA_FAST_YUV` | `1` | `0` uses the original color conversion before encoding |
| `LADA_XPU_CHANNELS_LAST` | `1` | channels_last weights for the PyTorch XPU restorer |
| `LADA_OV_PARALLEL_INFER` | unset | `1` disables the OpenVINO inference lock (for experiments only) |
| `LADA_OV_ZERO_COPY` | unset | `1` uses zero-copy OpenVINO tensors |

## Known pitfalls

- Always validate GPU concurrency changes on a full long video. Short clips never ran long enough to show the device-loss crash.
- Windows packaging: an outdated `msvcp140.dll` on `PATH` (e.g. from Amazon Corretto JDK 8) breaks torch in the frozen app. `package_executable.ps1` now hides such entries.
- On this laptop, run-to-run noise is about ±2–4 s per 50 s run. Compare with alternating, repeated runs.

## License

AGPL-3.0, same as upstream. See `LICENSE.md`.
