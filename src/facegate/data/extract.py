"""Run detection, alignment, quality cues and embedding over a dataset once.

Deep-network inference is the slow part of every experiment, so it is done
once per (image, degradation) pair and cached in a compressed ``.npz`` file.
All later experiments (calibration, metrics, ablations, tracking simulation)
read only this cache, which makes them fast and exactly repeatable.

Cache layout (arrays aligned row by row):

    items          JSON list of {path, identity, role, split, mated, variant, degradation}
    detected       (N,) bool   - a face was found
    cues           (N, 7)      - interpretable cues (without feature norm)
    emb_<model>    (N, 512)    - L2-normalised embedding per backbone
    norm_<model>   (N,)        - raw embedding length per backbone
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from facegate.align import align_face
from facegate.data.degrade import Degradation, apply
from facegate.detect import SCRFDDetector
from facegate.embed import ArcFaceEmbedder
from facegate.quality import measure_cues

# Cue columns stored in the cache, in this order (feature norm is added per backbone).
CUE_COLUMNS = [
    "log_sharpness",
    "log_eye_distance",
    "brightness",
    "contrast",
    "abs_yaw",
    "abs_pitch",
    "det_score",
]


def pick_central_face(dets, shape) -> int:
    """Index of the detection nearest the image centre.

    LFW images are centred on the labelled person, but often show other people
    too; choosing the most central face is the standard way to pick the subject.
    """
    h, w = shape[:2]
    centre = np.array([w / 2, h / 2])
    dist = [np.linalg.norm((d.bbox[:2] + d.bbox[2:]) / 2 - centre) for d in dets]
    return int(np.argmin(dist))


def _extract_chunk(
    items: list[dict],
    data_root: Path,
    detector: SCRFDDetector,
    embedders: list[ArcFaceEmbedder],
    desc: str,
    batch: int,
) -> dict:
    """Process one list of items and return the cache arrays for it."""
    n = len(items)
    detected = np.zeros(n, bool)
    cues = np.zeros((n, len(CUE_COLUMNS)), np.float32)
    embs = {e.name: np.zeros((n, 512), np.float32) for e in embedders}
    norms = {e.name: np.zeros(n, np.float32) for e in embedders}

    pending_idx: list[int] = []
    pending_crops: list[np.ndarray] = []

    def flush() -> None:
        if not pending_idx:
            return
        for embedder in embedders:
            e, nm = embedder.embed(pending_crops)
            embs[embedder.name][pending_idx] = e
            norms[embedder.name][pending_idx] = nm
        pending_idx.clear()
        pending_crops.clear()

    for i, item in enumerate(tqdm(items, desc=desc, mininterval=30)):
        image = cv2.imread(str(data_root / item["path"]))
        if image is None:
            continue
        image = apply(image, Degradation(**item["degradation"]))
        up = item.get("upscale", 1)
        if up > 1:  # tiny crops (TinyFace): enlarge and pad so the detector can see them
            image = cv2.resize(image, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
            image = cv2.copyMakeBorder(image, 32, 32, 32, 32, cv2.BORDER_CONSTANT)
        dets = detector.detect(image)
        if not dets:
            continue  # failure to acquire: recorded via `detected`
        det = dets[pick_central_face(dets, image.shape)]
        crop = align_face(image, det.kps)
        c = measure_cues(crop, det.kps, det.score)
        # Eye distance is reported in original-image pixels.
        cues[i] = [
            np.log1p(c.sharpness),
            np.log1p(c.eye_distance / up),
            c.brightness,
            c.contrast,
            abs(c.yaw),
            abs(c.pitch),
            c.det_score,
        ]
        detected[i] = True
        pending_idx.append(i)
        pending_crops.append(crop)
        if len(pending_idx) >= batch:
            flush()
    flush()

    arrays = {"detected": detected, "cues": cues}
    for name in embs:
        arrays[f"emb_{name}"] = embs[name]
        arrays[f"norm_{name}"] = norms[name]
    return arrays


def extract(
    items: list[dict],
    data_root: str | Path,
    detector: SCRFDDetector,
    embedders: list[ArcFaceEmbedder],
    out_path: str | Path,
    batch: int = 32,
    chunk: int = 1000,
    reverse: bool = False,
) -> Path:
    """Process ``items`` (each with ``path`` and ``degradation``) and save the cache.

    Work is split into chunks of ``chunk`` items saved under ``<out>.parts/``, so an
    interrupted run resumes where it stopped instead of starting over. A second
    process started with ``reverse=True`` works through the chunks from the end,
    so two CPU cores can share one job.
    """
    data_root, out_path = Path(data_root), Path(out_path)
    parts_dir = out_path.with_suffix(".parts")
    parts_dir.mkdir(parents=True, exist_ok=True)
    starts = list(range(0, len(items), chunk))
    parts: dict[int, dict] = {}
    for start in reversed(starts) if reverse else starts:
        part = parts_dir / f"{start:07d}.npz"
        chunk_items = items[start : start + chunk]
        chunk_sig = json.dumps(chunk_items, sort_keys=True)
        if part.exists():
            try:
                with np.load(part) as z:
                    if str(z["signature"]) == chunk_sig:
                        parts[start] = {k: z[k] for k in z.files if k != "signature"}
                        continue
            except (OSError, ValueError, KeyError):  # partial file from an interrupted write
                pass
        arrays = _extract_chunk(
            chunk_items,
            data_root,
            detector,
            embedders,
            f"{out_path.stem} {start}-{start + len(chunk_items)}",
            batch,
        )
        tmp = part.with_suffix(f".tmp{os.getpid()}.npz")
        np.savez_compressed(tmp, signature=np.array(chunk_sig), **arrays)
        os.replace(tmp, part)  # atomic: readers never see a half-written chunk
        parts[start] = arrays

    ordered = [parts[s] for s in starts]
    merged = {k: np.concatenate([p[k] for p in ordered]) for k in ordered[0]}
    merged["items"] = np.array(json.dumps(items))
    np.savez_compressed(out_path, **merged)
    return out_path


def load_cache(path: str | Path) -> dict:
    """Load a cache written by :func:`extract`; ``items`` is decoded from JSON."""
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    data["items"] = json.loads(str(data["items"]))
    return data
