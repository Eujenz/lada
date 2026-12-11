# SPDX-FileCopyrightText: Lada Authors
# SPDX-License-Identifier: AGPL-3.0

import logging
import os
import textwrap
import threading
import time

import cv2
import torch
import numpy as np

from lada import LOG_LEVEL
from lada.utils.threading_utils import EOF_MARKER, STOP_MARKER, StopMarker, EofMarker, PipelineQueue, PipelineThread, \
    ErrorMarker
from lada.utils import image_utils, video_utils, threading_utils, mask_utils, ImageTensor, Image
from lada.utils import visualization_utils
from lada.restorationpipeline.mosaic_detector import MosaicDetector
from lada.restorationpipeline.mosaic_detector import Clip, get_detection_report_lag
from lada.models.yolo.yolo11_segmentation_model import Yolo11SegmentationModel

logger = logging.getLogger(__name__)
logging.basicConfig(level=LOG_LEVEL)

def _restoration_workers() -> int:
    try:
        return max(1, int(os.environ.get("LADA_RESTORATION_WORKERS", "1")))
    except ValueError:
        return 1

def _queue_memory_bytes():
    try:
        return max(128, int(os.environ.get("LADA_QUEUE_MEMORY_MB", "512"))) * 1024 * 1024
    except ValueError:
        return 512 * 1024 * 1024

class FrameRestorer:
    def __init__(self, device, video_file, max_clip_length, mosaic_restoration_model_name,
                 mosaic_detection_model: Yolo11SegmentationModel, mosaic_restoration_model, preferred_pad_mode,
                 mosaic_detection=False):
        self.device = torch.device(device)
        self.mosaic_restoration_model_name = mosaic_restoration_model_name
        self.max_clip_length = max_clip_length
        self.video_meta_data = video_utils.get_video_meta_data(video_file)
        self.mosaic_detection_model = mosaic_detection_model
        self.mosaic_restoration_model = mosaic_restoration_model
        self.preferred_pad_mode = preferred_pad_mode
        self.start_ns = 0
        self.start_frame = 0
        self.mosaic_detection = mosaic_detection
        self.eof = False
        self.stop_requested = False

        queue_memory_limit = _queue_memory_bytes()

        max_frames_in_frame_restoration_queue = queue_memory_limit // (self.video_meta_data.video_width * self.video_meta_data.video_height * 3)
        self.frame_restoration_queue = PipelineQueue(name="frame_restoration_queue", maxsize=max_frames_in_frame_restoration_queue)

        max_clips_in_mosaic_clips_queue = max(1, queue_memory_limit // (self.max_clip_length * 256 * 256 * 4)) # 4 = 3 color channels + mask
        self.mosaic_clip_queue = PipelineQueue(name="mosaic_clip_queue", maxsize=max_clips_in_mosaic_clips_queue)

        max_clips_in_restored_clips_queue = max(1, queue_memory_limit // (self.max_clip_length * 256 * 256 * 4)) # 4 = 3 color channels + mask
        self.restored_clip_queue = PipelineQueue(name="restored_clip_queue", maxsize=max_clips_in_restored_clips_queue)

        # Elements carry the decoded frame (shared with the detector, so the video is decoded only once).
        # The detector must be able to run up to max_clip_length frames ahead of the frame restorer, otherwise the
        # restorer would wait for a clip the detector can't finish -> keep a margin above that.
        # Frames that are part of a scene are referenced by the scene anyway, so this mostly adds memory on stretches without mosaics.
        # With only that margin the detector can finish just one clip ahead, so concurrent clip restoration workers
        # starve (measured: clip queue never above 1). Allow up to ~3 clips of look-ahead within a memory budget
        # (LADA_DETECTION_QUEUE_MB, default 2048): 1080p gets it (-13% time), 4K stays near the minimum
        # (25 MB per frame; 4K is bound by paste-back/encoding anyway, measured no gain).
        min_frames = self.max_clip_length + 2 * get_detection_report_lag() + 16
        frame_bytes = self.video_meta_data.video_width * self.video_meta_data.video_height * 3
        try:
            budget = int(os.environ.get("LADA_DETECTION_QUEUE_MB", "2048")) * 1024 * 1024
        except ValueError:
            budget = 2048 * 1024 * 1024
        max_frames_in_frame_detection_queue = max(min_frames, min(min_frames + 2 * self.max_clip_length, budget // frame_bytes))
        if os.environ.get("LADA_DETECTION_QUEUE_FRAMES"):
            max_frames_in_frame_detection_queue = max(min_frames, int(os.environ["LADA_DETECTION_QUEUE_FRAMES"]))
        self.frame_detection_queue = PipelineQueue(name="frame_detection_queue", maxsize=max_frames_in_frame_detection_queue)

        self.mosaic_detector = MosaicDetector(self.mosaic_detection_model, self.video_meta_data,
                                              frame_detection_queue=self.frame_detection_queue,
                                              mosaic_clip_queue=self.mosaic_clip_queue,
                                              device=self.device,
                                              max_clip_length=self.max_clip_length,
                                              pad_mode=self.preferred_pad_mode,
                                              error_handler=self._on_worker_thread_error)

        self.clip_restoration_thread: PipelineThread | None = None
        self.clip_restoration_threads: list[PipelineThread] = []
        self.frame_restoration_thread: PipelineThread | None = None
        self.start_stop_lock: threading.Lock = threading.Lock()
        self.stop_requested = False

    def start(self, start_ns=0):
        with self.start_stop_lock:
            assert self.frame_restoration_thread is None and self.clip_restoration_thread is None, "Illegal State: Tried to start FrameRestorer when it's already running. You need to stop it first"
            assert self.mosaic_clip_queue.empty()
            assert self.restored_clip_queue.empty()
            assert self.frame_detection_queue.empty()
            assert self.frame_restoration_queue.empty()

            self.start_ns = start_ns
            self.start_frame = video_utils.offset_ns_to_frame_num(self.start_ns, self.video_meta_data.video_fps_exact)
            self.stop_requested = False

            self.frame_restoration_thread = PipelineThread(name="frame restoration worker", target=self._frame_restoration_worker, error_handler=self._on_worker_thread_error)
            # Optional extra clip restoration workers (LADA_RESTORATION_WORKERS, default 1) when the model supports
            # concurrent inference (OpenVINO): 2 concurrent clips gave ~13% at 1080p on Arc B390, BUT on a 73 min video
            # the GPU failed with CL_OUT_OF_RESOURCES -> UR_RESULT_ERROR_DEVICE_LOST at random points (18%, 76%), in
            # both zero-copy and copy mode. Off by default until a driver/OpenVINO update makes it stable.
            # Clips may then arrive out of order, which the frame restoration worker tolerates (it waits for all clips
            # starting at the current frame). The last worker to see EOF forwards it.
            models = [self.mosaic_restoration_model]
            if hasattr(self.mosaic_restoration_model, "clone") and not self.mosaic_detection:
                models += [self.mosaic_restoration_model.clone() for _ in range(_restoration_workers() - 1)]
            self._clip_workers_running = len(models)
            self._clip_workers_lock = threading.Lock()
            self.clip_restoration_threads = [
                PipelineThread(name="clip restoration worker" + (f" {i}" if i else ""), target=lambda m=model: self._clip_restoration_worker(m), error_handler=self._on_worker_thread_error)
                for i, model in enumerate(models)]
            self.clip_restoration_thread = self.clip_restoration_threads[0]

            self.mosaic_detector.start(start_ns=start_ns)
            for thread in self.clip_restoration_threads:
                thread.start()
            self.frame_restoration_thread.start()

    def stop(self):
        logger.debug("FrameRestorer: stopping...")
        start = time.time()
        with self.start_stop_lock:
            self.stop_requested = True

            self.mosaic_detector.stop()

            # unblock consumer
            threading_utils.put_queue_stop_marker(self.mosaic_clip_queue)
            # unblock producer
            threading_utils.empty_out_queue(self.restored_clip_queue)
            # wait until threads stopped (each worker passes the stop marker on to its siblings)
            for thread in self.clip_restoration_threads:
                thread.join()
                logger.debug(f"FrameRestorer: joined {thread.name}")
            self.clip_restoration_threads = []
            self.clip_restoration_thread = None

            # unblock consumer
            threading_utils.put_queue_stop_marker(self.frame_detection_queue)
            threading_utils.put_queue_stop_marker(self.restored_clip_queue)
            # unblock producer
            threading_utils.empty_out_queue(self.frame_restoration_queue)
            # wait until thread stopped
            if self.frame_restoration_thread:
                self.frame_restoration_thread.join()
                logger.debug("FrameRestorer: joined frame_restoration_thread")
            self.frame_restoration_thread = None

            # garbage collection
            threading_utils.empty_out_queue(self.mosaic_clip_queue)
            threading_utils.empty_out_queue(self.restored_clip_queue)
            threading_utils.empty_out_queue(self.frame_detection_queue)
            threading_utils.empty_out_queue(self.frame_restoration_queue)

            assert self.mosaic_clip_queue.empty()
            assert self.restored_clip_queue.empty()
            assert self.frame_detection_queue.empty()
            assert self.frame_restoration_queue.empty()

            logger.debug(f"FrameRestorer: stopped, took {time.time() - start}")
            self._dump_queue_stats()

    def _on_worker_thread_error(self, error: ErrorMarker):
        def stop_and_notify():
            self.stop()
            # unblock CLI/GUI consumer
            self.frame_restoration_queue.put(error)
        thread = threading.Thread(target=stop_and_notify, daemon=True)
        thread.start()

    def _dump_queue_stats(self):
        logger.debug(textwrap.dedent(f"""\
            FrameRestorer: Queue stats:
                frame_restoration_queue/wait-time-get: {self.frame_restoration_queue.stats[f"{self.frame_restoration_queue.name}_wait_time_get"]:.0f}
                frame_restoration_queue/wait-time-put: {self.frame_restoration_queue.stats[f"{self.frame_restoration_queue.name}_wait_time_put"]:.0f}
                frame_restoration_queue/max-qsize: {self.frame_restoration_queue.stats[f"{self.frame_restoration_queue.name}_max_size"]}/{self.frame_restoration_queue.maxsize}
                ---
                mosaic_clip_queue/wait-time-get: {self.mosaic_clip_queue.stats[f"{self.mosaic_clip_queue.name}_wait_time_get"]:.0f}
                mosaic_clip_queue/wait-time-put: {self.mosaic_clip_queue.stats[f"{self.mosaic_clip_queue.name}_wait_time_put"]:.0f}
                mosaic_clip_queue/max-qsize: {self.mosaic_clip_queue.stats[f"{self.mosaic_clip_queue.name}_max_size"]}/{self.mosaic_clip_queue.maxsize}
                ---
                frame_detection_queue/wait-time-get: {self.frame_detection_queue.stats[f"{self.frame_detection_queue.name}_wait_time_get"]:.0f}
                frame_detection_queue/wait-time-put: {self.frame_detection_queue.stats[f"{self.frame_detection_queue.name}_wait_time_put"]:.0f}
                frame_detection_queue/max-qsize: {self.frame_detection_queue.stats[f"{self.frame_detection_queue.name}_max_size"]}/{self.frame_detection_queue.maxsize}
                ---
                restored_clip_queue/wait-time-get: {self.restored_clip_queue.stats[f"{self.restored_clip_queue.name}_wait_time_get"]:.0f}
                restored_clip_queue/wait-time-put: {self.restored_clip_queue.stats[f"{self.restored_clip_queue.name}_wait_time_put"]:.0f}
                restored_clip_queue/max-qsize: {self.restored_clip_queue.stats[f"{self.restored_clip_queue.name}_max_size"]}/{self.restored_clip_queue.maxsize}
                ---
                frame_feeder_queue/wait-time-get: {self.mosaic_detector.frame_feeder_queue.stats[f"{self.mosaic_detector.frame_feeder_queue.name}_wait_time_get"]:.0f}
                frame_feeder_queue/wait-time-put: {self.mosaic_detector.frame_feeder_queue.stats[f"{self.mosaic_detector.frame_feeder_queue.name}_wait_time_put"]:.0f}
                frame_feeder_queue/max-qsize: {self.mosaic_detector.frame_feeder_queue.stats[f"{self.mosaic_detector.frame_feeder_queue.name}_max_size"]}/{self.mosaic_detector.frame_feeder_queue.maxsize}"""))

    def _restore_clip_frames(self, images: list[ImageTensor], model=None):
        model = model or self.mosaic_restoration_model
        if self.mosaic_restoration_model_name.startswith("deepmosaics"):
            from lada.restorationpipeline.deepmosaics_mosaic_restorer import DeepmosaicsMosaicRestorer
            assert isinstance(model, DeepmosaicsMosaicRestorer)
            restored_clip_images = model.restore(images)
        elif self.mosaic_restoration_model_name.startswith("basicvsrpp"):
            from lada.restorationpipeline.basicvsrpp_mosaic_restorer import BasicvsrppMosaicRestorer
            from lada.restorationpipeline.basicvsrpp_openvino import OpenVinoBasicvsrppRestorer
            assert isinstance(model, (BasicvsrppMosaicRestorer, OpenVinoBasicvsrppRestorer))
            restored_clip_images = model.restore(images)
        else:
            raise NotImplementedError()
        return restored_clip_images

    def _restore_frame(self, frame: ImageTensor, frame_num: int, restored_clips: list[Clip]):
        """
        Takes mosaic frame and restored clips and replaces mosaic regions in frame with restored content from the clips starting at the same frame number as mosaic frame.
        Pops starting frame from each restored clip in the process if they actually start at the same frame number as frame.
        """
        is_cpu_input = frame.device.type == 'cpu'
        target_dtype = torch.float32 if is_cpu_input else self.mosaic_restoration_model.dtype
        def _blend_gpu(blend_mask: torch.Tensor, clip_img: torch.Tensor, orig_clip_box: tuple[int, int, int, int]):
            t, l, b, r = orig_clip_box
            frame_roi = frame[t:b + 1, l:r + 1, :]
            roi_f = frame_roi.to(dtype=self.mosaic_restoration_model.dtype)
            temp = clip_img.to(dtype=self.mosaic_restoration_model.dtype, device=frame_roi.device)
            temp.sub_(roi_f)
            temp.mul_(blend_mask.unsqueeze(-1))
            temp.add_(roi_f)
            temp.round_().clamp_(0, 255)
            frame_roi[:] = temp

        def _blend_cpu(blend_mask: torch.Tensor, clip_img: torch.Tensor, orig_clip_box: tuple[int, int, int, int]):
            blend_mask = blend_mask.cpu().numpy()
            clip_img = clip_img.cpu().numpy()
            t, l, b, r = orig_clip_box
            frame_roi = frame[t:b + 1, l:r + 1, :].numpy()
            temp_buffer = np.empty_like(frame_roi, dtype=np.float32)
            np.subtract(clip_img, frame_roi, out=temp_buffer, dtype=np.float32)
            np.multiply(temp_buffer, blend_mask[..., None], out=temp_buffer)
            np.add(temp_buffer, frame_roi, out=temp_buffer)
            frame_roi[:] = temp_buffer.astype(np.uint8)
            
        def _blend_cpu_frame_on_device(blend_mask: torch.Tensor, clip_img: torch.Tensor, orig_clip_box: tuple[int, int, int, int]):
            # Frame lives in CPU memory but the restored clip is on the accelerator: upload only the ROI, blend there,
            # and copy the result back. Avoids two device->host copies plus float32 numpy math on the CPU per frame,
            # which competes with the restoration thread for CPU time / the GIL.
            t, l, b, r = orig_clip_box
            frame_roi = frame[t:b + 1, l:r + 1, :]
            roi_f = frame_roi.to(device=clip_img.device).float()
            temp = clip_img.float()
            temp.sub_(roi_f)
            temp.mul_(blend_mask.unsqueeze(-1))
            temp.add_(roi_f)
            temp.round_().clamp_(0, 255)
            frame_roi.copy_(temp.to(dtype=torch.uint8).cpu())

        blend_on_device = is_cpu_input and self.device.type != 'cpu'
        if blend_on_device:
            blend = _blend_cpu_frame_on_device
            target_dtype = torch.float32
        else:
            blend = _blend_cpu if is_cpu_input else _blend_gpu

        for buffered_clip in [c for c in restored_clips if c.frame_start == frame_num]:
            clip_img, clip_mask, orig_clip_box, orig_crop_shape, pad_after_resize, blend_weight = buffered_clip.pop()
            if blend_on_device:
                clip_img = clip_img.to(device=self.device)
                clip_mask = clip_mask.to(device=self.device)
                if clip_mask.ndim == 2:
                    # cv2.resize drops the channel dim of single channel masks; the torch resize path expects HWC
                    clip_mask = clip_mask.unsqueeze(-1)
            clip_img = image_utils.unpad_image(clip_img, pad_after_resize)
            clip_mask = image_utils.unpad_image(clip_mask, pad_after_resize)
            clip_img = image_utils.resize(clip_img, orig_crop_shape[:2])
            clip_mask = image_utils.resize(clip_mask, orig_crop_shape[:2],interpolation=cv2.INTER_NEAREST)
            blend_mask = mask_utils.create_blend_mask(clip_mask.to(device=self.device).float()).to(device=clip_img.device, dtype=target_dtype)
            if blend_weight < 1.0:
                # frame is shared with the previous clip of the same scene (already pasted): cross-fade into this clip
                blend_mask = blend_mask * blend_weight

            blend(blend_mask, clip_img, orig_clip_box)

    def _restore_clip(self, clip: Clip, model=None):
        """
        Restores each contained from of the mosaic clip. If self.mosaic_detection is True will instead draw mosaic detection
        boundaries on each frame.
        """
        if self.mosaic_detection:
            restored_clip_images = visualization_utils.draw_mosaic_detections(clip)
        else:
            restored_clip_images = self._restore_clip_frames(clip.frames, model)
        assert len(restored_clip_images) == len(clip.frames)

        for i in range(len(restored_clip_images)):
            assert clip.frames[i].shape == restored_clip_images[i].shape
            clip.frames[i] = restored_clip_images[i]

    def _collect_garbage(self, clip_buffer):
        processed_clips = list(filter(lambda _clip: len(_clip) == 0, clip_buffer))
        has_processed_clips = len(processed_clips) > 0
        for processed_clip in processed_clips:
            clip_buffer.remove(processed_clip)

        if has_processed_clips:
            if self.device.type == 'cuda':
                torch.cuda.empty_cache()
            elif self.device.type == 'mps':
                torch.mps.empty_cache()
            elif self.device.type == 'xpu':
                torch.xpu.empty_cache()

    def _clip_buffer_contains_all_cips_needed_for_current_restoration(self, current_frame_num, num_mosaic_detections, clip_buffer):
        num_clips_starting_at_frame = len([clip for clip in clip_buffer if clip.frame_start == current_frame_num])
        assert num_clips_starting_at_frame <= num_mosaic_detections
        return num_clips_starting_at_frame == num_mosaic_detections

    def _clip_restoration_worker(self, model=None):
        logger.debug("clip restoration worker: started")
        eof = False
        while not (eof or self.stop_requested):
            clip = self.mosaic_clip_queue.get()
            if self.stop_requested or clip is STOP_MARKER:
                logger.debug("clip restoration worker: mosaic_clip_queue consumer unblocked")
                if len(self.clip_restoration_threads) > 1:
                    threading_utils.put_queue_stop_marker(self.mosaic_clip_queue)  # wake up sibling workers
                break
            if clip is EOF_MARKER:
                eof = True
                with self._clip_workers_lock:
                    self._clip_workers_running -= 1
                    last_worker = self._clip_workers_running == 0
                if last_worker:
                    # every other worker has already put its last clip
                    self.restored_clip_queue.put(EOF_MARKER)
                else:
                    self.mosaic_clip_queue.put(EOF_MARKER)  # pass EOF on to a sibling worker
                if self.stop_requested:
                    logger.debug("clip restoration worker: restored_clip_queue producer unblocked")
                    break
            else:
                self._restore_clip(clip, model)
                # Release MPS driver cached memory to prevent unbounded growth
                if self.device.type == 'mps' and hasattr(torch.mps, 'empty_cache'):
                    torch.mps.empty_cache()
                self.restored_clip_queue.put(clip)
                if self.stop_requested:
                    logger.debug("clip restoration worker: restored_clip_queue producer unblocked")
                    break
        if eof:
            logger.debug("clip restoration worker: stopped itself, EOF")
        else:
            logger.debug("clip restoration worker: stopped by request")

    def _read_next_frame(self, expected_frame_num) -> tuple[int, torch.Tensor, int] | StopMarker | EofMarker:
        elem = self.frame_detection_queue.get()
        if self.stop_requested or elem is STOP_MARKER:
            logger.debug("frame restoration worker: frame_detection_queue consumer unblocked")
            return STOP_MARKER
        if elem is EOF_MARKER:
            return EOF_MARKER
        detection_frame_num, num_mosaics_detected, frame, frame_pts = elem
        assert detection_frame_num == expected_frame_num, f"frame detection queue out of sync: received {detection_frame_num} expected {expected_frame_num}"
        return num_mosaics_detected, frame, frame_pts

    def _read_next_clip(self, current_frame_num, clip_buffer) -> StopMarker | EofMarker | None:
        clip = self.restored_clip_queue.get()
        if self.stop_requested or clip is STOP_MARKER:
            logger.debug("frame restoration worker: restored_clip_queue consumer unblocked")
            return STOP_MARKER
        if clip is EOF_MARKER:
            return EOF_MARKER
        assert clip.frame_start >= current_frame_num, "clip queue out of sync!"
        clip_buffer.append(clip)
        return None

    def _frame_restoration_worker(self):
        logger.debug("frame restoration worker: started")
        # frames come already decoded from the mosaic detector via frame_detection_queue
        frame_num = self.start_frame
        queue_marker = None
        clip_buffer = []

        while not (self.eof or self.stop_requested):
            _frame_result = self._read_next_frame(frame_num)
            if self.stop_requested or _frame_result is STOP_MARKER:
                break
            if _frame_result is EOF_MARKER:
                self.eof = True
                self.frame_restoration_queue.put(EOF_MARKER)
                break
            num_mosaics_detected, frame, frame_pts = _frame_result
            if num_mosaics_detected > 0:
                while queue_marker is None and not self._clip_buffer_contains_all_cips_needed_for_current_restoration(frame_num, num_mosaics_detected, clip_buffer):
                    queue_marker = self._read_next_clip(frame_num, clip_buffer)
                if queue_marker is STOP_MARKER:
                    break

                self._restore_frame(frame, frame_num, clip_buffer)
                self.frame_restoration_queue.put((frame, frame_pts))
                if self.stop_requested:
                    logger.debug("frame restoration worker: frame_restoration_queue producer unblocked")
                    break
                self._collect_garbage(clip_buffer)
            else:
                self.frame_restoration_queue.put((frame, frame_pts))
                if self.stop_requested:
                    logger.debug("frame restoration worker: frame_restoration_queue producer unblocked")
                    break
            frame_num += 1
        if self.eof:
            logger.debug("frame restoration worker: stopped itself, EOF")
        else:
            logger.debug("frame restoration worker: stopped by request")

    def __iter__(self):
        return self

    def __next__(self) -> tuple[Image, int] | ErrorMarker | StopMarker:
        if self.eof and self.frame_restoration_queue.empty():
            raise StopIteration
        else:
            while True:
                elem = self.frame_restoration_queue.get()
                if self.stop_requested or elem is STOP_MARKER or isinstance(elem, ErrorMarker):
                    logger.debug("frame_restoration_queue consumer unblocked")
                    return elem
                if elem is EOF_MARKER:
                    raise StopIteration
                return elem

    def get_frame_restoration_queue(self) -> PipelineQueue:
        return self.frame_restoration_queue
