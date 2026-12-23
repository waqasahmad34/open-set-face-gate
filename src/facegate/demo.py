"""Reproducible video demo: enrol people from one clip, run the live pipeline on another.

The demo uses two openly licensed sample videos from Intel's
``intel-iot-devkit/sample-videos`` repository (CC BY 4.0). The same actors walk
towards the camera in both clips:

* ``face-demographics-walking.mp4``: used only for **enrolment**. Faces are
  tracked, and the sharpest crops of selected tracks become the gallery,
  under neutral labels (``Staff_A``, ...).
* ``face-demographics-walking-and-pause.mp4``: the **test** clip. It is run
  through the normal :class:`facegate.pipeline.FacePipeline`. Enrolled people
  should be KNOWN, everyone else UNKNOWN (alert), and small or blurred faces
  LOW_QUALITY.

Run with ``uv run facegate demo`` (see ``configs/demo.yaml``).
"""

from __future__ import annotations

import collections
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import requests
import yaml

from facegate.align import align_face
from facegate.config import Config
from facegate.decision import Outcome
from facegate.detect import SCRFDDetector
from facegate.embed import ArcFaceEmbedder
from facegate.gallery import Gallery
from facegate.models import model_path
from facegate.pipeline import FacePipeline
from facegate.quality import measure_cues
from facegate.track import IoUTracker

VIDEO_URL = "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/{name}"
# Pinned checksums: the demo is only reproducible with exactly these files.
VIDEO_SHA256 = {
    "face-demographics-walking.mp4":
        "91af68da819a9c0caab06c6c21414e6ebdb378ff28fee90e1f937165bc1007c6",
    "face-demographics-walking-and-pause.mp4":
        "d88ab9aa03634f66f8815db3dc940e1cdd80b098440effb20882e814fd206bf5",
}
COLOURS = {
    Outcome.KNOWN: (70, 170, 60),
    Outcome.UNKNOWN: (40, 60, 220),
    Outcome.LOW_QUALITY: (160, 160, 160),
}


def fetch_video(name: str, folder: Path) -> Path:
    """Download a sample video once (from GitHub) and return its path."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    if not path.exists():
        with requests.get(VIDEO_URL.format(name=name), stream=True, timeout=60) as r:
            r.raise_for_status()
            with path.open("wb") as out:
                for chunk in r.iter_content(1 << 20):
                    out.write(chunk)
    expected = VIDEO_SHA256.get(name)
    if expected and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"{path}: checksum mismatch; delete it and run again")
    return path


def track_faces(video: Path, detector: SCRFDDetector, step: int) -> dict[int, list]:
    """Run detection + tracking; return track id -> [(eye distance, frame, crop)]."""
    tracker = IoUTracker(max_missed=6)
    tracks: dict[int, list] = collections.defaultdict(list)
    cap = cv2.VideoCapture(str(video))
    frame_no = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_no % step == 0:
            dets = detector.detect(frame)
            ids = tracker.update(
                np.array([d.bbox for d in dets]).reshape(-1, 4), np.array([d.score for d in dets])
            )
            for d, tid in zip(dets, ids, strict=True):
                if tid >= 0:
                    crop = align_face(frame, d.kps)
                    tracks[tid].append(
                        (measure_cues(crop, d.kps, d.score).eye_distance, frame_no, crop)
                    )
        frame_no += 1
    cap.release()
    return tracks


def enroll_from_video(
    video: Path, people: dict[int, str], cfg: Config, out_dir: Path, per_person: int = 6
) -> Gallery:
    """Enrol the given track ids under the given labels, using their largest faces."""
    detector = SCRFDDetector(model_path(cfg.model.pack, "detector"), (640, 640))
    embedder = ArcFaceEmbedder(model_path(cfg.model.pack, "recognizer"))
    tracks = track_faces(video, detector, step=2)
    gallery = Gallery()
    rows = []
    for tid, label in people.items():
        best = sorted(tracks[tid], key=lambda t: -t[0])[:per_person]
        if not best:
            raise RuntimeError(f"track {tid} not found in {video.name}")
        crops = [c for _, _, c in best]
        gallery.enroll(label, embedder.embed(crops)[0])
        person_dir = out_dir / "people" / label
        person_dir.mkdir(parents=True, exist_ok=True)
        for k, crop in enumerate(crops):
            cv2.imwrite(str(person_dir / f"{k}.jpg"), crop)
        row = np.hstack(crops + [np.zeros_like(crops[0])] * (per_person - len(crops)))
        cv2.putText(row, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        rows.append(row)
    cv2.imwrite(str(out_dir / "enrolled_gallery.jpg"), np.vstack(rows))
    return gallery


def _draw(frame: np.ndarray, results, alert_banner: int) -> np.ndarray:
    for r in results:
        x1, y1, x2, y2 = r.detection.bbox.astype(int)
        colour = COLOURS[r.outcome]
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
        label = {
            Outcome.KNOWN: r.identity,
            Outcome.UNKNOWN: "UNKNOWN",
            Outcome.LOW_QUALITY: "low quality",
        }[r.outcome]
        text = f"#{r.track_id} {label}"
        if r.outcome != Outcome.LOW_QUALITY:
            text += f" {r.best_score:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), colour, -1)
        cv2.putText(
            frame,
            text,
            (x1 + 3, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    if alert_banner > 0:
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 28), (40, 60, 220), -1)
        cv2.putText(
            frame,
            "ALERT: unknown person",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    # Legend, bottom left, on a light panel so it reads on any background.
    h = frame.shape[0]
    cv2.rectangle(frame, (4, h - 58), (196, h - 2), (245, 245, 245), -1)
    y = h - 10
    for outcome, name in (
        (Outcome.KNOWN, "known"),
        (Outcome.UNKNOWN, "unknown"),
        (Outcome.LOW_QUALITY, "low quality (skipped)"),
    ):
        cv2.rectangle(frame, (10, y - 10), (22, y), COLOURS[outcome], -1)
        cv2.putText(
            frame, name, (28, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (30, 30, 30), 1, cv2.LINE_AA
        )
        y -= 16
    return frame


def run_demo(demo_cfg_path: str | Path, out_dir: str | Path = "results/demo") -> dict:
    """Enrol, process the test clip (with and optionally without the gate), write a summary."""
    spec = yaml.safe_load(Path(demo_cfg_path).read_text())
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = Config.load(spec["config"])

    video_dir = Path(spec.get("video_dir", "data/videos"))
    enrol_video = fetch_video(spec["enrol_video"], video_dir)
    test_video = fetch_video(spec["test_video"], video_dir)
    people = {int(k): v for k, v in spec["enrol_tracks"].items()}
    gallery = enroll_from_video(enrol_video, people, cfg, out_dir)

    cfg.alert.out_dir = str(out_dir / "alerts")
    results = {
        "with_gate": _process(cfg, gallery, test_video, spec, out_dir / "demo_annotated.mp4")
    }
    if spec.get("compare_without_gate"):
        # Same clip with the gate off and tau calibrated for the ungated system (E4 no_gate).
        metrics = json.loads(Path(spec["compare_without_gate"]).read_text())
        cfg.gate.quality = "none"
        cfg.decision.tau = metrics["E4_gated"]["r50"]["no_gate"]["tau"]
        cfg.alert.out_dir = str(out_dir / "alerts_no_gate")
        results["without_gate"] = _process(
            cfg, gallery, test_video, spec, out_dir / "demo_annotated_no_gate.mp4"
        )

    summary = {
        "enrol_video": spec["enrol_video"],
        "test_video": spec["test_video"],
        "licence": "CC BY 4.0, Intel Corporation (intel-iot-devkit/sample-videos)",
        "enrolled": list(people.values()),
        **results,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    if "without_gate" in results:
        comparison_still(out_dir, float(spec.get("still_time_s", 58.5)))
    return summary


def comparison_still(out_dir: Path, time_s: float) -> Path:
    """Side-by-side frame, gate on (left) vs gate off (right), for the report."""
    frames = []
    for name in ("demo_annotated.mp4", "demo_annotated_no_gate.mp4"):
        cap = cv2.VideoCapture(str(out_dir / name))
        cap.set(cv2.CAP_PROP_POS_MSEC, time_s * 1000)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise RuntimeError(f"could not read {name} at {time_s} s")
        frames.append(frame)
    for frame, title in zip(frames, ("Gate on", "Gate off"), strict=True):
        cv2.putText(
            frame,
            title,
            (frame.shape[1] - 110, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )
    path = out_dir / "demo_comparison.jpg"
    cv2.imwrite(str(path), np.hstack(frames))
    return path


def _process(cfg: Config, gallery: Gallery, test_video: Path, spec: dict, video_out: Path) -> dict:
    """Run the live pipeline on the test clip and write an annotated H.264 video."""
    shutil.rmtree(cfg.alert.out_dir, ignore_errors=True)
    pipe = FacePipeline(cfg, gallery)
    step = int(spec.get("frame_step", 2))
    cap = cv2.VideoCapture(str(test_video))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    raw_path = video_out.with_suffix(".avi")
    writer = None
    counts: collections.Counter = collections.Counter()
    track_outcomes: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    alerts, banner, frame_no = [], 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_no % step == 0:
            results = pipe.process(frame)
            for r in results:
                counts[r.outcome.value] += 1
                track_outcomes[r.track_id][r.identity or r.outcome.value] += 1
                if r.alerted:
                    alerts.append(
                        {
                            "track": r.track_id,
                            "time_s": round(frame_no / src_fps, 1),
                            "best_score": round(r.best_score, 3),
                        }
                    )
                    banner = int(1.5 * src_fps / step)  # show the banner for 1.5 s
            frame = _draw(frame, results, banner)
            banner = max(0, banner - 1)
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(
                    str(raw_path), cv2.VideoWriter_fourcc(*"MJPG"), src_fps / step, (w, h)
                )
            writer.write(frame)
        frame_no += 1
    cap.release()
    writer.release()

    if shutil.which("ffmpeg"):  # browser-friendly H.264 copy
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                str(raw_path),
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                str(video_out),
            ],
            check=True,
        )
        raw_path.unlink()
    else:
        video_out = raw_path
    return {
        "quality_gate": cfg.gate.quality,
        "tau": cfg.decision.tau,
        "min_quality": cfg.gate.min_quality,
        "face_verdicts": dict(counts),
        "tracks": {str(k): dict(v) for k, v in sorted(track_outcomes.items())},
        "alerts": alerts,
        "video": str(video_out),
    }
