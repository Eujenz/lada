"""Shared OpenVINO state for all models in the process.

On Intel Arc iGPUs (OpenVINO 2026.4) long runs failed with CL_OUT_OF_RESOURCES followed by a lost device
(UR_RESULT_ERROR_DEVICE_LOST) at random points (18%..92% of a 73 min video) when the YOLO detector and the
BasicVSR++ restorer each had their own ov.Core (separate GPU contexts) and ran inference concurrently from different
threads, next to PyTorch's own GPU context. One shared Core plus a process-wide lock around OpenVINO inference
keeps a single OpenVINO GPU context busy at a time.
"""
import os
import threading

_core = None
_core_lock = threading.Lock()

# Serializes OpenVINO inference calls of all models (LADA_OV_PARALLEL_INFER=1 disables it, for experiments).
_infer_lock = threading.Lock()


class _NoLock:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def get_core():
    global _core
    with _core_lock:
        if _core is None:
            import openvino as ov
            _core = ov.Core()
        return _core


def infer_lock():
    return _NoLock() if os.environ.get("LADA_OV_PARALLEL_INFER") == "1" else _infer_lock
