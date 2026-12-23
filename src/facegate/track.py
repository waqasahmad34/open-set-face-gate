"""Multi-frame tracking and the alert policy.

A single noisy frame should never trigger an alert. We therefore follow each
face across frames and only alert when one tracked person has been judged
UNKNOWN on several *good-quality* frames in a row.

The tracker is a compact IoU tracker in the spirit of ByteTrack (Zhang et al.,
ECCV 2022): confident detections are matched to existing tracks first, then
low-confidence detections get a second chance to extend unmatched tracks. This
keeps tracks alive through brief blur or occlusion, which is exactly when the
quality gate says LOW_QUALITY.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from facegate.decision import Outcome


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between boxes a (N, 4) and b (M, 4) in x1, y1, x2, y2 form."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


@dataclass
class Track:
    """State kept for one followed face."""

    track_id: int
    bbox: np.ndarray
    age: int = 0  # frames since the track was created
    missed: int = 0  # consecutive frames without a matching detection
    consecutive_unknown: int = 0  # good-quality UNKNOWN frames in a row
    last_identity: str | None = None
    best_quality: float = -np.inf
    last_alert_frame: int | None = None
    history: list[str] = field(default_factory=list)


class IoUTracker:
    """Greedy two-stage IoU tracker (ByteTrack-style association).

    Args:
        high_score: detections at or above this confidence are matched first.
        iou_threshold: minimum IoU to link a detection to a track.
        max_missed: frames a track survives without a detection.
    """

    def __init__(
        self, high_score: float = 0.6, iou_threshold: float = 0.3, max_missed: int = 15
    ) -> None:
        self.high_score = high_score
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.tracks: list[Track] = []
        self._next_id = 1

    @staticmethod
    def _greedy(iou: np.ndarray, threshold: float) -> list[tuple[int, int]]:
        """Greedy assignment by descending IoU (adequate for a few faces)."""
        pairs: list[tuple[int, int]] = []
        if iou.size == 0:
            return pairs
        iou = iou.copy()
        while True:
            t, d = np.unravel_index(iou.argmax(), iou.shape)
            if iou[t, d] < threshold:
                return pairs
            pairs.append((int(t), int(d)))
            iou[t, :] = -1
            iou[:, d] = -1

    def update(self, boxes: np.ndarray, scores: np.ndarray) -> list[int]:
        """Associate this frame's detections; returns a track id per detection."""
        assigned = [-1] * len(boxes)
        for track in self.tracks:
            track.age += 1
        unmatched_tracks = list(range(len(self.tracks)))

        for stage_mask in (scores >= self.high_score, scores < self.high_score):
            det_idx = [i for i in np.flatnonzero(stage_mask) if assigned[i] == -1]
            if not det_idx or not unmatched_tracks:
                continue
            track_boxes = np.array([self.tracks[t].bbox for t in unmatched_tracks])
            iou = iou_matrix(track_boxes, boxes[det_idx])
            pairs = self._greedy(iou, self.iou_threshold)
            for ti, di in pairs:
                track = self.tracks[unmatched_tracks[ti]]
                track.bbox = boxes[det_idx[di]]
                track.missed = 0
                assigned[det_idx[di]] = track.track_id
            matched = {self.tracks[unmatched_tracks[ti]].track_id for ti, _ in pairs}
            unmatched_tracks = [
                t for t in unmatched_tracks if self.tracks[t].track_id not in matched
            ]

        for t in unmatched_tracks:
            self.tracks[t].missed += 1
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]

        # Only confident detections may start new tracks.
        for i, box in enumerate(boxes):
            if assigned[i] == -1 and scores[i] >= self.high_score:
                self.tracks.append(Track(track_id=self._next_id, bbox=box))
                assigned[i] = self._next_id
                self._next_id += 1
        return assigned

    def get(self, track_id: int) -> Track | None:
        return next((t for t in self.tracks if t.track_id == track_id), None)


@dataclass
class AlertPolicy:
    """When does a tracked UNKNOWN become an alert?

    * ``min_unknown_frames``: good-quality UNKNOWN verdicts needed in a row.
    * ``cooldown_frames``: minimum gap between two alerts for the same track.

    LOW_QUALITY frames neither count nor reset the streak: the system simply has
    no new evidence. A KNOWN verdict resets the streak.
    """

    min_unknown_frames: int = 5
    cooldown_frames: int = 300

    def observe(
        self,
        track: Track,
        outcome: Outcome,
        frame_index: int,
        identity: str | None = None,
        quality: float | None = None,
    ) -> bool:
        """Record one verdict for a track; return True if an alert should fire."""
        track.history.append(outcome.value)
        if quality is not None:
            track.best_quality = max(track.best_quality, quality)
        if outcome == Outcome.KNOWN:
            track.consecutive_unknown = 0
            track.last_identity = identity
            return False
        if outcome == Outcome.LOW_QUALITY:
            return False
        track.consecutive_unknown += 1
        cooled = (
            track.last_alert_frame is None
            or frame_index - track.last_alert_frame >= self.cooldown_frames
        )
        if track.consecutive_unknown >= self.min_unknown_frames and cooled:
            track.last_alert_frame = frame_index
            return True
        return False
