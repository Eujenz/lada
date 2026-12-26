# SPDX-FileCopyrightText: Lada Authors
# SPDX-License-Identifier: AGPL-3.0
"""Restores only the parts of a video that contain mosaics.

1. scan_for_mosaics() runs the detection model on a few frames per second of the whole video.
2. restore_mosaic_segments() cuts the video at IDR frames (H.264 only), restores and re-encodes the groups of pictures
   that contain mosaics and copies all other packets, and the audio, unchanged.

Consecutive selected groups go through a single FrameRestorer run (as one temporary file), so the GPU is used exactly as in
the normal pipeline. Only where the picture format changes within the video (compilations) a new run is started.
Mosaics shorter than the sampling interval can be missed.
"""

import bisect
import itertools
import logging
import os
import queue
import shlex
import shutil
import threading
from dataclasses import dataclass, field, replace

import av
import torch

from lada.restorationpipeline.frame_restorer import FrameRestorer
from lada.utils import audio_utils, video_utils
from lada.utils.threading_utils import STOP_MARKER, ErrorMarker

logger = logging.getLogger(__name__)

SCAN_INTERVAL = 0.4       # seconds between checked frames
SCAN_READERS = 4          # parts of the video decoded in parallel
SCAN_SIZE = 640           # longer side of the checked frames, the detection model's input size
SURE_CONFIDENCE = 0.5     # less confident detections only count if a neighboring checked frame has one too
SEGMENT_PADDING = 0.5     # seconds without detections kept around mosaics
MAX_GAP = 2.0             # shorter unaffected stretches between two segments are restored too
CLEAN_SHARE = 0.001       # videos with mosaics in less than this share of their duration count as clean
MAX_SELECTED_SHARE = 0.9  # above this the normal pipeline is used

NAL_IDR, NAL_SPS, NAL_PPS = 5, 7, 8


class SelectiveNotSupported(Exception):
    """The video can't be restored partially. The normal pipeline has to be used."""


@dataclass
class ScanResult:
    duration: float                                      # seconds
    checked: int = 0                                     # number of checked frames
    hits: list[float] = field(default_factory=list)      # times of checked frames with mosaics, in seconds from the start

    @property
    def share(self) -> float:
        return len(self.hits) / self.checked if self.checked else 0.

    @property
    def is_clean(self) -> bool:
        return self.share < CLEAN_SHARE

    def ranges(self, max_gap=MAX_GAP) -> list[tuple[float, float]]:
        ranges = []
        for t in self.hits:
            if ranges and t - ranges[-1][1] <= max_gap:
                ranges[-1][1] = t
            else:
                ranges.append([t, t])
        return [(a, b) for a, b in ranges]


def filter_detections(detections: list[tuple[float, float]]) -> list[float]:
    """Times of the (time, confidence) detections that are confident or confirmed by a neighboring checked frame."""
    detections = sorted(detections)
    times = [t for t, _confidence in detections]
    near = SCAN_INTERVAL * 1.5
    return [t for i, (t, confidence) in enumerate(detections)
            if confidence >= SURE_CONFIDENCE or (i > 0 and t - times[i - 1] <= near) or (i + 1 < len(times) and times[i + 1] - t <= near)]


def scan_for_mosaics(path: str, detection_model, progress=None) -> ScanResult:
    # torchvision installs PyAV's log callback, which needs the GIL. A reader that stops early holds the GIL while it waits for
    # FFmpeg's decoder threads, so any log message of these would be a deadlock. Same workaround as in VideoReader.frames()
    av.logging.restore_default_callback()
    av.logging.set_libav_level(av.logging.ERROR)

    with av.open(path) as container:
        stream = container.streams.video[0]
        if not container.duration or not stream.average_rate:
            raise SelectiveNotSupported("unknown duration or frame rate")
        duration = container.duration / av.time_base
        start = float((stream.start_time or 0) * stream.time_base)
        tolerance = 0.5 / float(stream.average_rate)
        scale = min(1., SCAN_SIZE / max(stream.width, stream.height))
        width, height = (max(2, round(x * scale / 2) * 2) for x in (stream.width, stream.height))

    frames: queue.Queue = queue.Queue(maxsize=16)
    stop = threading.Event()
    errors = []

    def put(item):
        while not stop.is_set():
            try:
                return frames.put(item, timeout=0.5)
            except queue.Full:
                pass

    def read(part: int):
        begin = duration * part / SCAN_READERS
        end = duration * (part + 1) / SCAN_READERS if part + 1 < SCAN_READERS else float("inf")
        last = float("-inf")
        batch = []
        try:
            with av.open(path) as container:
                stream = container.streams.video[0]
                stream.thread_type = "AUTO"
                if limit := video_utils.get_cpu_thread_limit():
                    stream.thread_count = max(1, limit // SCAN_READERS)
                stream.codec_context.skip_frame = "NONREF"
                if part:
                    container.seek(int((begin + start) * av.time_base))
                for frame in container.decode(stream):
                    if stop.is_set():
                        return
                    if frame.pts is None:
                        continue
                    t = float(frame.pts * frame.time_base) - start
                    if t >= end:
                        break
                    if t < begin or t - last < SCAN_INTERVAL - tolerance:
                        continue
                    last = t
                    image = frame.reformat(width=width, height=height, format="bgr24", interpolation="BILINEAR").to_ndarray()
                    batch.append((t, torch.from_numpy(image)))
                    if len(batch) == 4:
                        put(batch)
                        batch = []
            if batch:
                put(batch)
        except Exception as e:
            errors.append(e)
        finally:
            put(None)

    threads = [threading.Thread(target=read, args=(part,), name=f"mosaic scan reader {part}", daemon=True) for part in range(SCAN_READERS)]
    for thread in threads:
        thread.start()
    detections = []
    checked = 0
    running = len(threads)
    expected = max(1., duration / SCAN_INTERVAL)
    try:
        while running:
            batch = frames.get()
            if batch is None:
                running -= 1
                continue
            images = [image for _t, image in batch]
            results = detection_model.inference_and_postprocess(detection_model.preprocess(images), images)
            detections += [(t, float(result.boxes.conf.max())) for (t, _image), result in zip(batch, results) if len(result.boxes)]
            checked += len(batch)
            if progress:
                progress(min(1., checked / expected))
    finally:
        stop.set()
        for thread in threads:
            thread.join()
    if errors:
        raise SelectiveNotSupported(f"scan failed: {errors[0]}")
    if checked < expected * 0.5:
        raise SelectiveNotSupported("too few frames could be checked")
    return ScanResult(duration, checked, filter_detections(detections))


# ---------------------------------------------------------------- H.264 packets

def split_nal_units(data: bytes) -> list[bytes]:
    """NAL units of a packet in MP4 format (4 byte length prefixes)."""
    units = []
    pos = 0
    while pos + 4 <= len(data):
        size = int.from_bytes(data[pos:pos + 4], "big")
        pos += 4
        if size == 0 or pos + size > len(data):
            raise SelectiveNotSupported("damaged H.264 packet")
        units.append(data[pos:pos + size])
        pos += size
    if pos != len(data):
        raise SelectiveNotSupported("damaged H.264 packet")
    return units


def split_annexb(data: bytes) -> list[bytes]:
    """NAL units of an encoder packet (start codes)."""
    return [unit for unit in (part.rstrip(b"\0") for part in data.split(b"\0\0\1")) if unit]


def join_nal_units(units: list[bytes]) -> bytes:
    return b"".join(len(unit).to_bytes(4, "big") + unit for unit in units)


def nal_types(units: list[bytes]) -> set[int]:
    return {unit[0] & 31 for unit in units}


def parameter_sets(avcc: bytes) -> list[bytes]:
    """SPS and PPS units of an avcC box (extradata of H.264 in MP4/MKV)."""
    if not avcc or avcc[0] != 1 or (avcc[4] & 3) != 3:
        raise SelectiveNotSupported("H.264 stream is not in MP4 format")
    units = []
    pos = 5
    for mask in (31, 255):
        count = avcc[pos] & mask
        pos += 1
        for _i in range(count):
            size = int.from_bytes(avcc[pos:pos + 2], "big")
            units.append(avcc[pos + 2:pos + 2 + size])
            pos += 2 + size
    if nal_types(units) != {NAL_SPS, NAL_PPS}:
        raise SelectiveNotSupported("H.264 parameter sets missing")
    return units


def with_parameter_sets(data: bytes, sets: list[bytes]) -> bytes:
    """Makes sure an IDR packet carries its own SPS/PPS: the decoder may have those of a re-encoded segment."""
    units = split_nal_units(data)
    if {NAL_SPS, NAL_PPS} <= nal_types(units):
        return data
    has_delimiter = units[0][0] & 31 == 9  # access unit delimiter: has to stay first
    rest = [unit for unit in units[has_delimiter:] if unit[0] & 31 not in (NAL_SPS, NAL_PPS)]
    return join_nal_units(units[:has_delimiter] + sets + rest)


def build_avcc(sets: list[bytes]) -> bytes:
    sps = [unit for unit in sets if unit[0] & 31 == NAL_SPS]
    pps = [unit for unit in sets if unit[0] & 31 == NAL_PPS]
    with_size = lambda units: b"".join(len(unit).to_bytes(2, "big") + unit for unit in units)
    return b"\x01" + sps[0][1:4] + bytes([0xFF, 0xE0 | len(sps)]) + with_size(sps) + bytes([len(pps)]) + with_size(pps)


@dataclass(frozen=True)
class PictureFormat:
    width: int
    height: int
    pix_fmt: str
    color_range: int
    colorspace: int
    color_primaries: int
    color_trc: int
    sample_aspect_ratio: object

    def check_supported(self):
        # colorspace: BT.709, unspecified, BT.601. Reading and encoding use the same matrix, so the values are preserved
        if self.pix_fmt != "yuv420p" or self.width % 2 or self.height % 2 or self.color_range == 2 or self.colorspace not in (1, 2, 5, 6):
            raise SelectiveNotSupported("pixel format")


def read_picture_format(sets: list[bytes], idr_packet: bytes) -> PictureFormat:
    decoder = av.CodecContext.create("h264", "r")
    decoder.extradata = build_avcc(sets)
    decoder.thread_count = 1
    frames = decoder.decode(av.Packet(idr_packet)) + decoder.decode(None)
    if not frames:
        raise SelectiveNotSupported("damaged IDR frame")
    return PictureFormat(frames[0].width, frames[0].height, frames[0].format.name, int(decoder.color_range), int(decoder.colorspace),
                         int(decoder.color_primaries), int(decoder.color_trc), decoder.sample_aspect_ratio)


# --------------------------------------------------------------------- planning

@dataclass
class PacketIndex:
    time_base: object
    pts: list[int]       # in decoding order
    dts: list[int]
    idr: list[int]       # indices of the IDR packets
    sets: list[list[bytes]]        # SPS/PPS units valid from each IDR packet on
    formats: list[PictureFormat]   # of each IDR packet


def index_packets(path: str) -> PacketIndex:
    pts, dts, idr, sets, formats = [], [], [], [], []
    known_formats = {}
    with av.open(path) as container:
        stream = container.streams.video[0]
        current = parameter_sets(stream.codec_context.extradata)
        for packet in container.demux(stream):
            if packet.size == 0:
                continue
            if packet.pts is None or packet.dts is None or packet.is_corrupt or packet.is_discard:
                raise SelectiveNotSupported("video has packets without timestamps or damaged packets")
            if packet.is_keyframe:
                data = bytes(packet)
                units = split_nal_units(data)
                # the video can change its format within the stream
                own = [unit for unit in units if unit[0] & 31 in (NAL_SPS, NAL_PPS)]
                if {NAL_SPS, NAL_PPS} <= nal_types(own):
                    current = own
                elif own:
                    raise SelectiveNotSupported("incomplete H.264 parameter sets")
                if NAL_IDR in nal_types(units):
                    key = tuple(current)
                    if key not in known_formats:
                        known_formats[key] = read_picture_format(current, data)
                    idr.append(len(pts))
                    sets.append(current)
                    formats.append(known_formats[key])
            pts.append(packet.pts)
            dts.append(packet.dts)
        time_base = stream.time_base
    if not idr or idr[0] != 0:
        raise SelectiveNotSupported("video does not start with an IDR frame")
    if len(set(pts)) != len(pts) or any(b <= a for a, b in zip(dts, dts[1:])):
        raise SelectiveNotSupported("irregular timestamps")
    # every group must be displayed completely before the next one
    for a, b in zip(idr, idr[1:]):
        if max(pts[a:b]) >= pts[b]:
            raise SelectiveNotSupported("overlapping groups of pictures")
    return PacketIndex(time_base, pts, dts, idr, sets, formats)


def plan_segments(index: PacketIndex, hits: list[float]) -> list[tuple[int, int]]:
    """Packet ranges [first, last) to restore. They start and end at IDR frames."""
    origin = index.pts[0]
    seconds = lambda i: float((index.pts[i] - origin) * index.time_base)
    segments = []
    for n, first in enumerate(index.idr):
        is_last = n + 1 == len(index.idr)
        last = len(index.pts) if is_last else index.idr[n + 1]
        begin, end = seconds(first), float("inf") if is_last else seconds(last)
        i = bisect.bisect_left(hits, begin - SEGMENT_PADDING)
        if i == len(hits) or hits[i] >= end + SEGMENT_PADDING:
            continue
        # one segment has one picture format
        if segments and begin - segments[-1][2] <= MAX_GAP and len(set(index.formats[segments[-1][3]:n + 1])) == 1:
            segments[-1][1:3] = [last, end]
        else:
            segments.append([first, last, end, n])
    return [(first, last) for first, last, _end, _n in segments]


# -------------------------------------------------------------------- restoring

def get_segment_encoder(encoder: str, encoder_options: str) -> tuple[str, dict]:
    """The re-encoded segments have to be H.264 like the rest of the video, whatever encoder is configured."""
    if encoder in ("h264_qsv", "libx264"):
        tokens = shlex.split(encoder_options)
        options = {tokens[i].lstrip("-"): tokens[i + 1] for i in range(0, len(tokens), 2)}
    elif encoder.endswith("_qsv"):
        encoder, options = "h264_qsv", {"preset": "veryslow", "global_quality": "20"}
    else:
        # NVENC, VideoToolbox, AMF, AV1...: only a part of the video is encoded, so the CPU is fast enough on any device
        encoder, options = "libx264", {"preset": "medium", "crf": "18"}
    options.pop("bf", None)  # packets have to come out in display order, see _create_encoder()
    options["forced_idr" if encoder == "h264_qsv" else "forced-idr"] = "1"
    if encoder == "h264_qsv":
        # with several frames in flight ~10% of short encodes failed with "Invalid FrameType:0" (Arc B390)
        options["async_depth"] = "1"
    return encoder, options


def check_supported(path: str, output_path: str):
    if os.path.splitext(output_path)[1].lower() not in (".mp4", ".m4v", ".mov", ".mkv"):
        raise SelectiveNotSupported("output file type")
    with av.open(path) as container:
        stream = container.streams.video[0]
        codec = stream.codec_context
        if codec.name != "h264":
            raise SelectiveNotSupported(f"only H.264 videos are supported, this is {codec.name}")
        parameter_sets(codec.extradata)
    audio_codec = audio_utils.get_audio_codec(path)
    if audio_codec and not audio_utils.is_output_container_compatible_with_input_audio_codec(audio_codec, output_path):
        raise SelectiveNotSupported(f"audio codec {audio_codec} has to be converted")


def _write_selected(path: str, segments: list[tuple[int, int]], index: PacketIndex, output_path: str):
    """Copies the packets of the segments (of one format) into one file, with the gaps between them removed."""
    group = index.idr.index(segments[0][0])
    with av.open(path) as source, av.open(output_path, "w") as target:
        stream = source.streams.video[0]
        target_stream = target.add_stream_from_template(stream)
        # the header of the source describes its first picture format only
        target_stream.codec_context.extradata = build_avcc(index.sets[group])
        target_stream.codec_context.width, target_stream.codec_context.height = index.formats[group].width, index.formats[group].height
        if segments[0][0] > 0:
            source.seek(index.pts[segments[0][0]], stream=stream)
        remaining = iter(segments)
        first, last = next(remaining)
        shift = index.dts[first]
        i = None
        for packet in source.demux(stream):
            if packet.size == 0:
                continue
            i = bisect.bisect_left(index.dts, packet.dts) if i is None else i + 1
            if index.dts[i] != packet.dts:
                raise SelectiveNotSupported("irregular timestamps after seeking")
            if i >= last:
                following = next(remaining, None)
                if following is None:
                    break
                previous_first, previous_last = first, last
                first, last = following
                # continue after everything displayed or decoded so far
                end = max(max(index.pts[previous_first:previous_last]), index.dts[previous_last - 1]) - shift
                step = max(1, index.pts[previous_last] - max(index.pts[previous_first:previous_last]))
                shift = index.dts[first] - (end + step)
            if i < first:
                continue
            packet.pts -= shift
            packet.dts -= shift
            packet.stream = target_stream
            target.mux(packet)


def _encoded_packets(frame_restorer: FrameRestorer, segment_lengths: list[int], codec: av.VideoCodecContext, on_frame):
    """Yields the re-encoded packets (MP4 format), exactly one per frame, in order."""
    starts = set()
    total = 0
    for length in segment_lengths:
        starts.add(total)
        total += length
    count = 0
    for elem in frame_restorer:
        if elem is STOP_MARKER or isinstance(elem, ErrorMarker):
            raise RuntimeError("frame restorer stopped prematurely")
        if count >= total:
            raise SelectiveNotSupported("more frames than packets")
        image, _pts = elem
        if isinstance(image, torch.Tensor):
            image = image.cpu().numpy()
        if image.shape[:2] != (codec.height, codec.width):
            raise SelectiveNotSupported("unexpected frame size")
        frame = video_utils.to_encoder_frame(image, codec.pix_fmt, is_bgr=True)
        frame.pts = count
        frame.time_base = codec.time_base
        frame.pict_type = av.video.frame.PictureType.I if count in starts else av.video.frame.PictureType.NONE
        count += 1
        yield from codec.encode(frame)
        on_frame()
    if count != total:
        raise SelectiveNotSupported(f"{count} frames decoded from {total} packets")
    yield from codec.encode(None)


def _create_encoder(picture: PictureFormat, frame_rate, encoder: str, encoder_options: str) -> av.VideoCodecContext:
    name, options = get_segment_encoder(encoder, encoder_options)
    codec = av.CodecContext.create(name, "w")
    codec.width, codec.height = picture.width, picture.height
    codec.pix_fmt = "nv12" if name.endswith("_qsv") else "yuv420p"
    codec.framerate = frame_rate
    codec.time_base = 1 / frame_rate
    codec.gop_size = max(1, round(float(frame_rate) * 2))
    codec.max_b_frames = 0  # packets then come out in display order, so the timestamps of the source fit
    # the picture keeps the source's YUV values, so it has to be labeled the same way
    codec.color_range, codec.colorspace = picture.color_range, picture.colorspace
    codec.color_primaries, codec.color_trc = picture.color_primaries, picture.color_trc
    if picture.sample_aspect_ratio:
        codec.sample_aspect_ratio = picture.sample_aspect_ratio
    codec.options = options
    return codec


def _restored_packets(path: str, selected_path: str, segments: list[tuple[int, int]], index: PacketIndex, frame_rate,
                      create_frame_restorer, on_frame, encoder: str, encoder_options: str):
    """Yields the re-encoded packets of all segments. Consecutive segments with the same format are processed together."""
    picture_formats = dict(zip(index.idr, index.formats))
    for picture, part in itertools.groupby(segments, key=lambda segment: picture_formats[segment[0]]):
        part = list(part)
        frame_restorer = None
        try:
            _write_selected(path, part, index, selected_path)
            frame_restorer = create_frame_restorer(selected_path)
            frame_restorer.start()
            codec = _create_encoder(picture, frame_rate, encoder, encoder_options)
            yield from _encoded_packets(frame_restorer, [last - first for first, last in part], codec, on_frame)
        finally:
            if frame_restorer is not None:
                frame_restorer.stop()
            if os.path.exists(selected_path):
                os.remove(selected_path)


def restore_mosaic_segments(path: str, output_path: str, temp_dir: str, segments: list[tuple[int, int]], index: PacketIndex,
                            create_frame_restorer, create_progressbar, encoder: str, encoder_options: str):
    """create_frame_restorer(path) is called with files that hold the segments, create_progressbar(video_metadata) once."""
    selected_frames = 0
    for first, last in segments:
        index.formats[index.idr.index(first)].check_supported()
        selected_frames += last - first
    name, extension = os.path.splitext(os.path.basename(output_path))
    selected_path = os.path.join(temp_dir, f"{name}.segments.tmp.mp4")
    result_path = os.path.join(temp_dir, f"{name}.tmp{extension}")
    progressbar = create_progressbar(replace(video_utils.get_video_meta_data(path), frames_count=selected_frames))
    encoded = None
    success = False
    try:
        progressbar.init()
        with av.open(path) as source, av.open(result_path, "w") as target:
            video = source.streams.video[0]
            streams = [video] + list(source.streams.audio[:1])
            targets = {stream.index: target.add_stream_from_template(stream) for stream in streams}
            sets = dict(zip(index.idr, index.sets))
            encoded = _restored_packets(path, selected_path, segments, index, video.average_rate, create_frame_restorer,
                                        progressbar.update, encoder, encoder_options)
            remaining = iter(segments)
            first, last = next(remaining)
            segment_pts = sorted(index.pts[first:last])
            i = -1
            for packet in source.demux(streams):
                if packet.size == 0:
                    continue
                if packet.stream.index != video.index:
                    packet.stream = targets[packet.stream.index]
                    target.mux(packet)
                    continue
                i += 1
                if i == last:
                    following = next(remaining, None)
                    if following is not None:
                        first, last = following
                        segment_pts = sorted(index.pts[first:last])
                if first <= i < last:
                    new = next(encoded, None)
                    if new is None:
                        raise SelectiveNotSupported("encoder returned too few packets")
                    units = split_annexb(bytes(new))
                    if i == first and not {NAL_IDR, NAL_SPS, NAL_PPS} <= nal_types(units):
                        raise SelectiveNotSupported("encoder did not start the segment with an IDR frame")
                    out = av.Packet(join_nal_units(units))
                    out.pts = segment_pts[i - first]
                    out.is_keyframe = NAL_IDR in nal_types(units)
                elif i in sets:
                    out = av.Packet(with_parameter_sets(bytes(packet), sets[i]))
                    out.pts = packet.pts
                    out.is_keyframe = True
                else:
                    out = packet
                out.dts, out.duration, out.time_base = index.dts[i], packet.duration, index.time_base
                out.stream = targets[video.index]
                target.mux(out)
            if next(encoded, None) is not None:
                raise SelectiveNotSupported("encoder returned too many packets")
        success = True
    finally:
        if encoded is not None:
            encoded.close()  # stops the frame restorer
        progressbar.error = not success
        progressbar.close(ensure_completed_bar=success)
        if not success and os.path.exists(result_path):
            os.remove(result_path)
    shutil.move(result_path, output_path)
