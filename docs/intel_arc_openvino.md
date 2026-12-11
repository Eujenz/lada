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

| Area | Change |
|---|---|
| Restoration | BasicVSR++ runs with OpenVINO on the GPU. The network is exported in small static-shape parts, and the clip loop stays in Python. Falls back to PyTorch on any error. |
| Detection | YOLO runs with OpenVINO on the GPU, with cheaper CPU mask post-processing. |
| Stability | All OpenVINO models share one `ov.Core`, and inference is serialized by a process-wide lock. Without this, long videos (1 h+) crashed with `CL_OUT_OF_RESOURCES` / `DEVICE_LOST`. |
| Paste-back | Separable box blur instead of a 2D convolution whose kernel grows with the mosaic size. |
| Encoding | BGR is converted straight to NV12/I420 with OpenCV. |
| Pipeline | Detection can run up to ~3 clips ahead (memory-budgeted queue). Decoded frames are passed through instead of decoding the video twice. |
| Quality | Short detection gaps are filled. Consecutive clips overlap and cross-fade. Crop boxes are smoothed over time. |
| Responsiveness | `LADA_CPU_THREADS` caps decode and torch CPU threads, so the rest of the system stays usable. |
| Metadata | Clear errors for image-pipe files (e.g. broken HLS downloads) and for garbage frame counts from OpenCV. |

## Results (Arc B390)

| Test | Before | After |
|---|---|---|
| 30 s 1080p clip, end to end | 57.1 s | ~26 s |
| 20 s 4K60 clip | 135–177 s (after the OpenVINO restoration step) | 50–64 s |
| 73 min 1080p video | crashed 3 of 3 runs | completes in ~40 min (~55 fps) |
| 8 h 720p24 video | — | completes in ~3 h (63 fps) |

The "before" column starts from Lada 0.11.0 with PyTorch XPU.

## Installation

Follow the upstream install guide for your OS and use the `intel` extra. It now also installs `openvino`:

```shell
uv sync --extra intel
```

On first use, the OpenVINO models are exported next to the weights in `model_weights/*_openvino_model/`.
This takes about a minute. The restoration export is redone automatically when the weights change.

## Environment variables

All variables are optional; the defaults are what was measured to work best on the B390.

| Variable | Default | Meaning |
|---|---|---|
| `LADA_RESTORATION_BACKEND` | `openvino` on xpu, else `torch` | Restoration backend: `openvino` or `torch` |
| `LADA_RESTORATION_OV_DEVICE` | `GPU` | OpenVINO device for restoration |
| `LADA_YOLO_BACKEND` | `openvino` on xpu, else `torch` | Detection backend |
| `LADA_YOLO_OV_DEVICE` | `GPU` | OpenVINO device for detection (`NPU` was not faster) |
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
