"""Face detection with SCRFD (ONNX).

SCRFD is an anchor-based single-stage detector. For each of three feature
strides (8, 16, 32) the network predicts, per anchor point:

* a face score,
* box distances (left, top, right, bottom) from the anchor centre,
* 5 landmark offsets (eyes, nose tip, mouth corners).

This module re-implements the small amount of post-processing needed (anchor
decoding and non-maximum suppression) so that the project depends only on
``onnxruntime`` rather than the full InsightFace package.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

# Silence a harmless warning about the batch dimension declared in the ONNX file.
ort.set_default_logger_severity(3)


@dataclass
class Detection:
    """One detected face in image pixel coordinates."""

    bbox: np.ndarray  # (4,) x1, y1, x2, y2
    score: float  # detector confidence in [0, 1]
    kps: np.ndarray  # (5, 2) landmarks: left eye, right eye, nose, left mouth, right mouth

    @property
    def width(self) -> float:
        return float(self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return float(self.bbox[3] - self.bbox[1])


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Greedy non-maximum suppression; returns indices of kept boxes."""
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[1:][iou <= iou_threshold]
    return keep


class SCRFDDetector:
    """Thin wrapper around an SCRFD ONNX model.

    Args:
        model_file: path to ``det_10g.onnx`` or ``det_500m.onnx``.
        input_size: network input (width, height); must be multiples of 32.
            Smaller is faster; 640 is the reference setting.
        score_threshold: minimum face confidence to keep a detection.
        nms_threshold: IoU above which overlapping boxes are suppressed.
    """

    STRIDES = (8, 16, 32)
    NUM_ANCHORS = 2  # anchors per location in the released SCRFD models

    def __init__(
        self,
        model_file: str | Path,
        input_size: tuple[int, int] = (640, 640),
        score_threshold: float = 0.5,
        nms_threshold: float = 0.4,
        threads: int | None = None,
    ) -> None:
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(model_file), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = input_size
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self._anchor_cache: dict[tuple[int, int, int], np.ndarray] = {}

    def _anchors(self, height: int, width: int, stride: int) -> np.ndarray:
        """Anchor centres for one feature map, repeated NUM_ANCHORS times."""
        key = (height, width, stride)
        if key not in self._anchor_cache:
            grid = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
            centres = (grid * stride).reshape(-1, 2)
            centres = np.repeat(centres, self.NUM_ANCHORS, axis=0)
            self._anchor_cache[key] = centres
        return self._anchor_cache[key]

    def detect(self, image_bgr: np.ndarray, max_faces: int = 0) -> list[Detection]:
        """Detect faces in a BGR image.

        The image is letter-boxed into the network input (aspect ratio kept,
        padded bottom/right), so coordinates can be mapped back with one scale.
        Results are sorted by area, largest first; ``max_faces`` > 0 truncates.
        """
        in_w, in_h = self.input_size
        img_h, img_w = image_bgr.shape[:2]
        scale = min(in_w / img_w, in_h / img_h)
        new_w, new_h = int(round(img_w * scale)), int(round(img_h * scale))
        canvas = np.zeros((in_h, in_w, 3), dtype=np.uint8)
        canvas[:new_h, :new_w] = cv2.resize(image_bgr, (new_w, new_h))

        # SCRFD expects RGB, normalised as (x - 127.5) / 128.
        blob = cv2.dnn.blobFromImage(
            canvas, 1.0 / 128.0, (in_w, in_h), (127.5, 127.5, 127.5), swapRB=True
        )
        outputs = self.session.run(None, {self.input_name: blob})

        n = len(self.STRIDES)
        all_scores, all_boxes, all_kps = [], [], []
        for level, stride in enumerate(self.STRIDES):
            scores = outputs[level].reshape(-1)
            box_dist = outputs[level + n].reshape(-1, 4) * stride
            kps_dist = outputs[level + 2 * n].reshape(-1, 10) * stride
            centres = self._anchors(in_h // stride, in_w // stride, stride)

            keep = scores >= self.score_threshold
            if not keep.any():
                continue
            c = centres[keep]
            d = box_dist[keep]
            boxes = np.stack(
                [c[:, 0] - d[:, 0], c[:, 1] - d[:, 1], c[:, 0] + d[:, 2], c[:, 1] + d[:, 3]], axis=1
            )
            kps = kps_dist[keep].reshape(-1, 5, 2) + c[:, None, :]
            all_scores.append(scores[keep])
            all_boxes.append(boxes)
            all_kps.append(kps)

        if not all_scores:
            return []
        scores = np.concatenate(all_scores)
        boxes = np.concatenate(all_boxes) / scale
        kps = np.concatenate(all_kps) / scale

        keep_idx = _nms(boxes, scores, self.nms_threshold)
        detections = [Detection(boxes[i], float(scores[i]), kps[i]) for i in keep_idx]
        detections.sort(key=lambda d: d.width * d.height, reverse=True)
        return detections[:max_faces] if max_faces > 0 else detections
