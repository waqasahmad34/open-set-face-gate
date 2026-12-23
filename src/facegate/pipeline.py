"""End-to-end processing of one video frame.

frame -> detect -> align -> cues + embedding -> quality score -> gate
      -> gallery match -> KNOWN / UNKNOWN / LOW_QUALITY -> tracker -> alert
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from facegate import env
from facegate.alert import AlertEvent, AlertSink, TelegramSink
from facegate.align import align_face
from facegate.config import Config
from facegate.decision import Outcome, decide
from facegate.detect import Detection, SCRFDDetector
from facegate.embed import ArcFaceEmbedder
from facegate.gallery import Gallery
from facegate.models import model_path
from facegate.quality import QualityGate, measure_cues
from facegate.track import AlertPolicy, IoUTracker


@dataclass
class FaceResult:
    """Everything the pipeline decided about one face in one frame."""

    detection: Detection
    track_id: int
    outcome: Outcome
    identity: str | None
    best_score: float
    quality: float
    alerted: bool


class FacePipeline:
    """Stateful pipeline for a live stream (keeps tracks between frames)."""

    def __init__(self, cfg: Config, gallery: Gallery) -> None:
        threads = cfg.model.threads or None
        self.cfg = cfg
        self.detector = SCRFDDetector(
            model_path(cfg.model.pack, "detector"),
            (cfg.model.det_size, cfg.model.det_size),
            cfg.model.det_threshold,
            threads=threads,
        )
        self.embedder = ArcFaceEmbedder(
            model_path(cfg.model.pack, "recognizer"), name=cfg.model.pack, threads=threads
        )
        self.gallery = gallery
        self.gate = QualityGate(
            cfg.gate.min_quality,
            cfg.gate.min_eye_distance,
            cfg.gate.max_abs_yaw,
            cfg.gate.min_det_score,
        )
        self.quality_model = None
        if cfg.gate.quality == "learned":
            self.quality_model = joblib.load(cfg.gate.quality_model)
        self.tracker = IoUTracker(high_score=max(cfg.model.det_threshold, 0.6))
        self.policy = AlertPolicy(cfg.alert.min_unknown_frames, cfg.alert.cooldown_frames)
        # Telegram is on if the config asks for it or FACEGATE_TELEGRAM=true (.env).
        use_telegram = cfg.alert.telegram or env.flag("FACEGATE_TELEGRAM")
        self.sink = (TelegramSink if use_telegram else AlertSink)(cfg.alert.out_dir)
        self.frame_index = 0

    def _quality(self, cue_vector: np.ndarray, feature_norm: float) -> float:
        """Quality score according to the configured gate type."""
        if self.cfg.gate.quality == "none":
            return float("inf")
        if self.cfg.gate.quality == "norm":
            return feature_norm
        return float(self.quality_model.predict(cue_vector[None])[0])

    def assess(self, frame_bgr: np.ndarray) -> list[tuple]:
        """Detect faces and score their quality, without matching or tracking.

        Returns ``(detection, aligned_crop, quality, passes_gate)`` per face.
        Used by ``facegate capture`` to keep only photos the gate would accept.
        """
        out = []
        for det in self.detector.detect(frame_bgr):
            crop = align_face(frame_bgr, det.kps)
            _, norms = self.embedder.embed([crop])
            cues = measure_cues(crop, det.kps, det.score)
            cues.feature_norm = float(norms[0])
            quality = self._quality(cues.as_vector(), cues.feature_norm)
            passed = self.cfg.gate.quality == "none" or self.gate.passes(cues, quality)
            out.append((det, crop, quality, passed))
        return out

    def process(self, frame_bgr: np.ndarray) -> list[FaceResult]:
        detections = self.detector.detect(frame_bgr)
        if not detections:
            self.tracker.update(np.zeros((0, 4)), np.zeros(0))
            self.frame_index += 1
            return []

        crops = [align_face(frame_bgr, d.kps) for d in detections]
        embeddings, norms = self.embedder.embed(crops)
        best_idx, best_scores = (
            self.gallery.match(embeddings)
            if len(self.gallery)
            else (np.zeros(len(crops), int), np.full(len(crops), -1.0))
        )
        track_ids = self.tracker.update(
            np.array([d.bbox for d in detections]), np.array([d.score for d in detections])
        )

        results = []
        for i, det in enumerate(detections):
            cues = measure_cues(crops[i], det.kps, det.score)
            cues.feature_norm = float(norms[i])
            quality = self._quality(cues.as_vector(), cues.feature_norm)
            passed = self.cfg.gate.quality == "none" or self.gate.passes(cues, quality)
            outcome = decide(float(best_scores[i]), self.cfg.decision.tau, passed)
            identity = self.gallery.names[best_idx[i]] if outcome == Outcome.KNOWN else None

            alerted = False
            track = self.tracker.get(track_ids[i]) if track_ids[i] != -1 else None
            if track is not None:
                alerted = self.policy.observe(track, outcome, self.frame_index, identity, quality)
                if alerted:
                    x1, y1, x2, y2 = det.bbox.astype(int)
                    h, w = frame_bgr.shape[:2]
                    pad = int(0.3 * (x2 - x1))
                    snap = frame_bgr[
                        max(0, y1 - pad) : min(h, y2 + pad), max(0, x1 - pad) : min(w, x2 + pad)
                    ]
                    self.sink.send(
                        AlertEvent(
                            track.track_id,
                            self.frame_index,
                            float(best_scores[i]),
                            quality,
                            time.time(),
                        ),
                        snap,
                    )
            results.append(
                FaceResult(
                    det, track_ids[i], outcome, identity, float(best_scores[i]), quality, alerted
                )
            )
        self.frame_index += 1
        return results


def enroll_from_folder(cfg: Config, folder: str | Path) -> Gallery:
    """Build a gallery from ``folder/<person name>/*.jpg`` (largest face per image)."""
    folder = Path(folder)
    detector = SCRFDDetector(model_path(cfg.model.pack, "detector"))
    embedder = ArcFaceEmbedder(model_path(cfg.model.pack, "recognizer"))
    import cv2  # local import keeps module import light

    gallery = Gallery()
    for person in sorted(p for p in folder.iterdir() if p.is_dir()):
        crops = []
        for image_path in sorted(person.glob("*")):
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            dets = detector.detect(image, max_faces=1)
            if dets:
                crops.append(align_face(image, dets[0].kps))
        if crops:
            gallery.enroll(person.name, embedder.embed(crops)[0])
            print(f"enrolled {person.name}: {len(crops)} image(s)")
    return gallery
