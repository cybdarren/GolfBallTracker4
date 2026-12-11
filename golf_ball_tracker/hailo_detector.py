"""Thin async wrapper around HailoRT's InferModel API for a YOLO HEF with on-chip NMS.

Frames go in as BGR (OpenCV / picamera2 "RGB888" layout), are letterboxed to the model input in RGB
(the colour order the model was trained on), and detections come back as an Nx5 float32 array of
[x1, y1, x2, y2, score] in the original frame's pixel coordinates.
"""
import logging
from collections import deque
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from hailo_platform import HEF, FormatType, HailoSchedulingAlgorithm, VDevice

log = logging.getLogger(__name__)
PAD_VALUE = 114  # ultralytics letterbox grey


@dataclass
class Letterbox:
    scale: float
    pad_x: int
    pad_y: int


def letterbox(frame_rgb: np.ndarray, width: int, height: int) -> tuple[np.ndarray, Letterbox]:
    h, w = frame_rgb.shape[:2]
    scale = min(width / w, height / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    out = np.full((height, width, 3), PAD_VALUE, np.uint8)
    px, py = (width - nw) // 2, (height - nh) // 2
    out[py:py + nh, px:px + nw] = cv2.resize(frame_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, Letterbox(scale, px, py)


def decode_nms(raw, lb: Letterbox, in_w: int, in_h: int, frame_w: int, frame_h: int,
               score_thres: float, max_dets: int) -> np.ndarray:
    """HailoRT NMS-by-class output (list per class of (N, 5) [ymin, xmin, ymax, xmax, score],
    normalised to the model input) -> Nx5 [x1, y1, x2, y2, score] in frame pixels."""
    rows = []
    for class_dets in raw:  # one class for this model, but stay general
        for ymin, xmin, ymax, xmax, score in np.asarray(class_dets, np.float32).reshape(-1, 5):
            if score < score_thres:
                continue
            x1 = (xmin * in_w - lb.pad_x) / lb.scale
            y1 = (ymin * in_h - lb.pad_y) / lb.scale
            x2 = (xmax * in_w - lb.pad_x) / lb.scale
            y2 = (ymax * in_h - lb.pad_y) / lb.scale
            rows.append([np.clip(x1, 0, frame_w - 1), np.clip(y1, 0, frame_h - 1),
                         np.clip(x2, 0, frame_w - 1), np.clip(y2, 0, frame_h - 1), score])
    dets = np.array(rows, np.float32).reshape(-1, 5)
    return dets[np.argsort(-dets[:, 4])[:max_dets]]


class HailoDetector:
    def __init__(self, hef_path: str | Path, score_thres: float = 0.2, max_dets: int = 20,
                 max_jobs: int = 3):
        hef_path = str(hef_path)
        params = VDevice.create_params()
        params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
        params.group_id = "SHARED"   # lets other Hailo apps share the device
        self._vdevice = VDevice(params)

        hef = HEF(hef_path)
        self.in_h, self.in_w, _ = hef.get_input_vstream_infos()[0].shape
        self._out_names = [o.name for o in hef.get_output_vstream_infos()]

        self._model = self._vdevice.create_infer_model(hef_path)
        self._model.set_batch_size(1)
        self._model.input().set_format_type(FormatType.UINT8)
        for name in self._out_names:
            self._model.output(name).set_format_type(FormatType.FLOAT32)
        self._ctx = self._model.configure()
        self._configured = self._ctx.__enter__()

        self.score_thres, self.max_dets, self.max_jobs = score_thres, max_dets, max_jobs
        self._jobs: deque = deque()
        log.info("HEF %s loaded: input %dx%d, outputs %s", Path(hef_path).name, self.in_w, self.in_h, self._out_names)

    def submit(self, frame_bgr: np.ndarray, on_result: Callable[[np.ndarray | None, Exception | None], None]):
        """Queue one frame. on_result(dets, error) is called from a HailoRT thread when done."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        model_in, lb = letterbox(rgb, self.in_w, self.in_h)
        bindings = self._configured.create_bindings(output_buffers={
            n: np.empty(self._model.output(n).shape, np.float32) for n in self._out_names})
        bindings.input().set_buffer(model_in)

        while len(self._jobs) >= self.max_jobs:
            self._jobs.popleft().wait(10000)
        self._configured.wait_for_async_ready(timeout_ms=10000)
        done = partial(self._on_done, bindings=bindings, lb=lb, frame_shape=frame_bgr.shape, on_result=on_result)
        self._jobs.append(self._configured.run_async([bindings], done))

    def _on_done(self, completion_info, bindings, lb, frame_shape, on_result):
        if completion_info.exception:
            on_result(None, completion_info.exception)
            return
        try:
            raw = bindings.output(self._out_names[0]).get_buffer()
            dets = decode_nms(raw, lb, self.in_w, self.in_h, frame_shape[1], frame_shape[0],
                              self.score_thres, self.max_dets)
            on_result(dets, None)
        except Exception as e:  # never let an exception escape into HailoRT's thread
            on_result(None, e)

    def wait_all(self) -> None:
        while self._jobs:
            self._jobs.popleft().wait(10000)

    def close(self) -> None:
        self.wait_all()
        self._ctx.__exit__(None, None, None)
        release = getattr(self._vdevice, "release", None)
        if release:
            release()
