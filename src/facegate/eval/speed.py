"""E7: time each pipeline stage on the current machine (CPU only)."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from facegate.align import align_face
from facegate.detect import SCRFDDetector
from facegate.embed import ArcFaceEmbedder
from facegate.models import model_path
from facegate.quality import measure_cues


def _time(fn, repeats: int) -> float:
    """Median wall time of ``fn`` in milliseconds (after one warm-up call)."""
    fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000)
    return float(np.median(samples))


def benchmark(image_paths: list[Path], det_sizes=(320, 640), repeats: int = 20) -> dict:
    """Per-stage latency for one face, using real images from the dataset."""
    images = [cv2.imread(str(p)) for p in image_paths]
    images = [im for im in images if im is not None]
    if not images:
        raise FileNotFoundError("no readable images for the speed benchmark")
    img = images[0]
    out: dict = {"image_shape": list(img.shape), "repeats": repeats}

    for size in det_sizes:
        det = SCRFDDetector(model_path("buffalo_l", "detector"), (size, size))
        out[f"detect_scrfd10g_{size}_ms"] = _time(lambda d=det: d.detect(img), repeats)
    det = SCRFDDetector(model_path("buffalo_l", "detector"), (320, 320))
    face = det.detect(img)[0]
    out["align_ms"] = _time(lambda: align_face(img, face.kps), repeats)
    crop = align_face(img, face.kps)
    out["quality_cues_ms"] = _time(lambda: measure_cues(crop, face.kps, face.score), repeats)
    for pack, label in (("buffalo_l", "r50"), ("buffalo_s", "mbf")):
        emb = ArcFaceEmbedder(model_path(pack, "recognizer"), name=label)
        out[f"embed_{label}_ms"] = _time(lambda e=emb: e.embed(crop), repeats)
    for label in ("r50", "mbf"):
        total = (
            out["detect_scrfd10g_320_ms"]
            + out["align_ms"]
            + out["quality_cues_ms"]
            + out[f"embed_{label}_ms"]
        )
        out[f"total_one_face_{label}_ms"] = total
        out[f"fps_one_face_{label}"] = 1000.0 / total
    return out
