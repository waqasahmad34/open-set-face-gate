"""Command-line interface: ``uv run facegate <command> --help``.

Typical order for reproducing the paper:

    facegate download-models
    facegate prepare           # build the open-set protocol from data/lfw
    facegate extract           # detection + embeddings for every image (slow, cached)
    facegate evaluate          # all experiments, figures, tables, calibrated config
    facegate speed             # per-stage timing on this machine

Live demo (settings come from .env, see .env.example):

    facegate setup                 # models + .env, once
    facegate capture --name Waqas  # camera takes the photos and enrols the person
    facegate live                  # recognise people and alert on strangers
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from facegate import env, window
from facegate.config import Config

BACKBONE_PACKS = {"r50": "buffalo_l", "mbf": "buffalo_s"}


LIVE_COMMANDS = {"setup", "capture", "enroll", "live", "people"}


def _cfg(args) -> Config:
    """Experiments use configs/default.yaml; live-demo commands use FACEGATE_CONFIG."""
    if args.config:
        return Config.load(args.config)
    if args.command in LIVE_COMMANDS:
        return Config.load(env.get("FACEGATE_CONFIG"))
    return Config.load("configs/default.yaml")


def cmd_download_models(args) -> None:
    from facegate.models import download_pack

    for pack in ("buffalo_l", "buffalo_s"):
        print("ready:", download_pack(pack))


def cmd_prepare(args) -> None:
    from facegate.data.protocol import build_protocol, save_protocol, scan_lfw, summarize

    cfg = _cfg(args)
    people = scan_lfw(Path(cfg.data.root) / "lfw")
    samples = build_protocol(
        people,
        cfg.data.min_images_known,
        cfg.data.gallery_per_id,
        cfg.data.max_probes_per_id,
        cfg.data.n_unknown,
        cfg.data.seed,
    )
    save_protocol(samples, Path(args.results) / "protocol.json")
    summary = {
        "lfw_identities": len(people),
        "lfw_images": sum(len(v) for v in people.values()),
        **summarize(samples),
    }
    (Path(args.results) / "protocol_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def _items(samples, degradations) -> list[dict]:
    items = []
    for s in samples:
        for v, d in enumerate(degradations(s)):
            items.append(
                {
                    "path": s.path,
                    "identity": s.identity,
                    "role": s.role,
                    "split": s.split,
                    "mated": s.mated,
                    "variant": v,
                    "label": d.label,
                    "degradation": d.__dict__,
                }
            )
    return items


def cmd_extract(args) -> None:
    from facegate.data.degrade import TYPES, Degradation, random_variants
    from facegate.data.extract import extract
    from facegate.data.protocol import load_protocol
    from facegate.detect import SCRFDDetector
    from facegate.embed import ArcFaceEmbedder
    from facegate.models import model_path

    cfg = _cfg(args)
    samples = load_protocol(Path(args.results) / "protocol.json")
    rng = np.random.default_rng(cfg.data.seed)
    threads = cfg.model.threads or None
    detector = SCRFDDetector(
        model_path("buffalo_l", "detector"),
        (cfg.model.det_size, cfg.model.det_size),
        cfg.model.det_threshold,
        threads=threads,
    )
    embedders = [
        ArcFaceEmbedder(model_path(BACKBONE_PACKS[b], "recognizer"), name=b, threads=threads)
        for b in cfg.data.backbones
    ]
    root = Path(cfg.data.root) / "lfw"
    cache = Path(cfg.data.cache)

    gallery = [s for s in samples if s.role == "gallery"]
    probes = [s for s in samples if s.role == "probe"]
    variant_map = {id(s): random_variants(cfg.data.variants, rng) for s in probes}

    # E2 sweep: a fixed subset of test probes under every type and severity.
    test_m = [s for s in probes if s.split == "test" and s.mated]
    test_nm = [s for s in probes if s.split == "test" and not s.mated]
    pick = rng.permutation(len(test_m))[: cfg.data.sweep_per_class]
    pick_nm = rng.permutation(len(test_nm))[: cfg.data.sweep_per_class]
    sweep = [test_m[i] for i in pick] + [test_nm[i] for i in pick_nm]
    sweep_degs = [Degradation()] + [
        Degradation(t, s, seed=1000 * s + i) for i, t in enumerate(TYPES) for s in (1, 2, 3)
    ]

    jobs = {
        "gallery": _items(gallery, lambda s: [Degradation()]),
        "probes": _items(probes, lambda s: variant_map[id(s)]),
        "sweep": _items(sweep, lambda s: sweep_degs),
    }
    for name in args.only or jobs:
        print(f"{name}: {len(jobs[name])} images")
        extract(jobs[name], root, detector, embedders, cache / f"{name}.npz", reverse=args.reverse)


def cmd_extract_tinyface(args) -> None:
    from facegate.data.extract import extract
    from facegate.data.tinyface import build_tinyface_items
    from facegate.detect import SCRFDDetector
    from facegate.embed import ArcFaceEmbedder
    from facegate.models import model_path

    cfg = _cfg(args)
    root = Path(cfg.data.root) / "tinyface"
    gallery, probes = build_tinyface_items(root, cfg.data.seed)
    threads = cfg.model.threads or None
    detector = SCRFDDetector(
        model_path("buffalo_l", "detector"), (192, 192), cfg.model.det_threshold, threads=threads
    )
    embedders = [
        ArcFaceEmbedder(model_path(BACKBONE_PACKS[b], "recognizer"), name=b, threads=threads)
        for b in cfg.data.backbones
    ]
    out = Path(cfg.data.cache) / "tinyface"
    for name, items in (("gallery", gallery), ("probes", probes)):
        print(f"tinyface {name}: {len(items)} images")
        extract(items, root, detector, embedders, out / f"{name}.npz")


def cmd_evaluate_tinyface(args) -> None:
    from facegate.eval.experiments import run_all
    from facegate.eval.plots import make_all

    cfg = _cfg(args)
    results = Path(args.results) / "tinyface"
    run_all(Path(cfg.data.cache) / "tinyface", results, cfg.data.backbones, cfg.data.seed)
    for p in make_all(results / "metrics.json", results / "figures"):
        print("wrote", p)


def cmd_evaluate(args) -> None:
    from facegate.eval.experiments import MAIN_REJECT, run_all
    from facegate.eval.plots import make_all

    cfg = _cfg(args)
    results = Path(args.results)
    metrics = run_all(cfg.data.cache, results, cfg.data.backbones, cfg.data.seed)
    for p in make_all(results / "metrics.json", results / "figures"):
        print("wrote", p)

    # Deployment settings for the live demo, from the ResNet-50 learned gate.
    op = metrics["E4_gated"]["r50"]["learned"][f"reject_{MAIN_REJECT}"]
    calibrated = {
        "model": {"pack": "buffalo_l", "det_size": 640, "det_threshold": 0.5},
        "gate": {
            "quality": "learned",
            "quality_model": str(results / "quality_model_r50.joblib"),
            "min_quality": round(op["q_min"], 6),
            # Hard checks off: the experiments evaluate the quality score alone.
            "min_eye_distance": 0.0,
            "max_abs_yaw": 1.0e9,
            "min_det_score": 0.0,
        },
        "decision": {"tau": round(op["tau"], 6)},
        "alert": {
            "min_unknown_frames": 5,
            "cooldown_frames": 300,
            "telegram": False,
            "out_dir": "runs/alerts",
        },
    }
    Path(args.calibrated).write_text(
        "# Written by `facegate evaluate`: thresholds chosen on validation identities.\n"
        + yaml.safe_dump(calibrated, sort_keys=False)
    )
    print("wrote", args.calibrated)


def cmd_speed(args) -> None:
    from facegate.data.protocol import load_protocol
    from facegate.eval.speed import benchmark

    cfg = _cfg(args)
    samples = load_protocol(Path(args.results) / "protocol.json")[:5]
    out = benchmark([Path(cfg.data.root) / "lfw" / s.path for s in samples])
    (Path(args.results) / "speed.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def cmd_paper_assets(args) -> None:
    from facegate.eval.paper import make, render_readme, render_report

    for p in make(args.results, "paper"):
        print("wrote", p)
    if Path("docs/report_template.md").exists():
        print("wrote", render_report(args.results, "docs"))
    print("wrote", render_readme(args.results, "README.md"))


def cmd_demo(args) -> None:
    from facegate.demo import run_demo

    summary = run_demo(args.demo_config, args.out)
    for mode in ("with_gate", "without_gate"):
        if mode in summary:
            r = summary[mode]
            print(
                mode,
                json.dumps(
                    {
                        "face_verdicts": r["face_verdicts"],
                        "alerts": r["alerts"],
                        "video": r["video"],
                    }
                ),
            )


def _source(value: str):
    """A webcam index ("0") or a file path / URL."""
    return int(value) if value.isdigit() else value


def _enroll_all(cfg: Config) -> None:
    """Rebuild the gallery from every person folder under FACEGATE_PEOPLE_DIR."""
    from facegate.pipeline import enroll_from_folder

    people, out = Path(env.get("FACEGATE_PEOPLE_DIR")), Path(env.get("FACEGATE_GALLERY"))
    gallery = enroll_from_folder(cfg, people)
    out.parent.mkdir(parents=True, exist_ok=True)
    gallery.save(out)
    print(f"gallery: {len(gallery)} people ({', '.join(gallery.names)}) -> {out}.npy/.json")


def cmd_setup(args) -> None:
    import shutil

    from facegate.models import download_pack

    if not Path(".env").exists():
        shutil.copy(".env.example", ".env")
        print("created .env from .env.example (edit it to change the camera or Telegram)")
    else:
        print(".env already exists, left unchanged")
    print("ready:", download_pack(_cfg(args).model.pack))
    print("next: uv run facegate capture --name <your name>")


def cmd_capture(args) -> None:
    """Open the camera, take good photos of one person, save them and enrol."""
    import time

    import cv2

    from facegate.align import crop_with_margin
    from facegate.gallery import Gallery
    from facegate.pipeline import FacePipeline

    cfg = _cfg(args)
    name = args.name.strip().replace(" ", "_")
    if not name or "/" in name or "\\" in name or name.startswith("."):
        raise SystemExit("give a plain name, e.g. --name Waqas")
    count = args.count or int(env.get("FACEGATE_CAPTURE_COUNT"))
    display = env.flag("FACEGATE_DISPLAY") and not args.no_display
    folder = Path(env.get("FACEGATE_PEOPLE_DIR")) / name
    if args.replace and folder.exists():
        for old in folder.glob("*.jpg"):
            old.unlink()
    folder.mkdir(parents=True, exist_ok=True)

    pipe = FacePipeline(cfg, Gallery())
    cap = cv2.VideoCapture(_source(args.source or env.get("FACEGATE_CAMERA")))
    if not cap.isOpened():
        raise SystemExit("could not open the camera; check FACEGATE_CAMERA in .env")
    print(f"capturing {count} photos of {name}: look at the camera, turn your head a little")
    taken, last, started = 0, 0.0, time.time()
    try:
        while taken < count:
            ok, frame = cap.read()
            if not ok:
                raise SystemExit("the camera stopped sending frames")
            faces = pipe.assess(frame)
            view = frame.copy()
            if len(faces) == 1:
                det, _, quality, passed = faces[0]
                x1, y1, x2, y2 = det.bbox.astype(int)
                colour = (60, 160, 60) if passed else (150, 150, 150)
                cv2.rectangle(view, (x1, y1), (x2, y2), colour, 2)
                # One sharp, well-placed face, and some time since the last photo.
                if passed and time.time() - last >= args.interval:
                    taken += 1
                    last = time.time()
                    # Save only the face, not the room behind it.
                    photo = crop_with_margin(frame, det.bbox)
                    cv2.imwrite(str(folder / f"{int(last * 1000)}.jpg"), photo)
                    print(f"  photo {taken}/{count} (quality {quality:.2f})")
            hint = (
                "only one person in view please"
                if len(faces) > 1
                else ("no face found" if not faces else f"{name}: {taken}/{count}")
            )
            cv2.putText(view, hint, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 70, 200), 2)
            if display and not window.show("facegate capture", view):
                break
            if time.time() - started > args.timeout:
                print(f"stopped after {args.timeout:.0f} s; improve the light and try again")
                break
    finally:
        cap.release()
        if display:
            window.close_all()
    if taken == 0:
        raise SystemExit("no usable photo was taken")
    print(f"saved {taken} photo(s) to {folder}")
    _enroll_all(cfg)
    print("done. Start recognition with: uv run facegate live")


def cmd_enroll(args) -> None:
    _enroll_all(_cfg(args))


def cmd_people(args) -> None:
    """List enrolled people, or remove one (photos and template)."""
    import shutil

    people = Path(env.get("FACEGATE_PEOPLE_DIR"))
    if args.remove:
        target = people / args.remove
        if not target.is_dir():
            raise SystemExit(f"{args.remove} is not enrolled")
        shutil.rmtree(target)
        print(f"removed {args.remove}")
        _enroll_all(_cfg(args))
        return
    names = sorted(p.name for p in people.iterdir() if p.is_dir()) if people.is_dir() else []
    for n in names:
        print(f"{n}: {len(list((people / n).glob('*.jpg')))} photo(s)")
    if not names:
        print("nobody enrolled yet: uv run facegate capture --name <name>")


def cmd_live(args) -> None:
    import cv2

    from facegate.decision import Outcome
    from facegate.gallery import Gallery
    from facegate.pipeline import FacePipeline

    cfg = _cfg(args)
    gallery_path = Path(env.get("FACEGATE_GALLERY"))
    if not gallery_path.with_suffix(".npy").exists():
        raise SystemExit("nobody is enrolled yet: run `uv run facegate capture --name <name>`")
    try:
        pipe = FacePipeline(cfg, Gallery.load(gallery_path))
    except RuntimeError as exc:  # e.g. Telegram on without credentials
        raise SystemExit(str(exc)) from None
    cap = cv2.VideoCapture(_source(args.source or env.get("FACEGATE_CAMERA")))
    if not cap.isOpened():
        raise SystemExit("could not open the camera; check FACEGATE_CAMERA in .env")
    display = env.flag("FACEGATE_DISPLAY") and not args.no_display
    save = args.save if args.save is not None else env.get("FACEGATE_SAVE_VIDEO")
    colours = {
        Outcome.KNOWN: (60, 160, 60),
        Outcome.UNKNOWN: (40, 70, 200),
        Outcome.LOW_QUALITY: (150, 150, 150),
    }
    print(
        f"recognising {len(pipe.gallery)} enrolled people"
        + (" (press q or close the window to stop)" if display else "")
    )
    writer = None
    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            frame_no = pipe.frame_index
            for r in pipe.process(frame):
                x1, y1, x2, y2 = r.detection.bbox.astype(int)
                label = r.identity or r.outcome.value
                # Text size follows the frame size: about 1.6 at 1080p, 1.0 at 720p.
                scale = max(0.8, frame.shape[0] / 675)
                thick = max(2, round(scale * 2))
                colour = colours[r.outcome]
                cv2.rectangle(frame, (x1, y1), (x2, y2), colour, thick)
                text = f"#{r.track_id} {label} {r.best_score:.2f}"
                (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
                pad = int(8 * scale)
                top = max(0, y1 - th - base - 2 * pad)  # stay on screen near the top
                # Filled label in the box colour with white text, readable on any background.
                cv2.rectangle(
                    frame, (x1, top), (x1 + tw + 2 * pad, top + th + base + 2 * pad), colour, -1
                )
                cv2.putText(
                    frame,
                    text,
                    (x1 + pad, top + pad + th),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    scale,
                    (255, 255, 255),
                    thick,
                    cv2.LINE_AA,
                )
                if r.alerted:
                    print(f"ALERT: unknown person, track {r.track_id}, frame {frame_no}")
            if save:
                if writer is None:
                    Path(save).parent.mkdir(parents=True, exist_ok=True)
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(save, cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
                writer.write(frame)
            if display and not window.show("facegate live", frame):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if display:
            window.close_all()
        if writer is not None:
            writer.release()
            print("saved annotated video to", save)
    print(f"done. Alerts are in {cfg.alert.out_dir}/alerts.jsonl")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="facegate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--config",
        default=None,
        help="YAML config (default: configs/default.yaml; live commands use FACEGATE_CONFIG)",
    )
    parser.add_argument("--results", default="results")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("download-models", help="fetch InsightFace ONNX models (checksummed)")
    sub.add_parser("prepare", help="build the LFW open-set protocol")
    p = sub.add_parser("extract", help="detection, cues and embeddings for all images")
    p.add_argument("--only", nargs="*", choices=["gallery", "probes", "sweep"])
    p.add_argument(
        "--reverse",
        action="store_true",
        help="process chunks from the end (run alongside a normal extract)",
    )
    p = sub.add_parser("evaluate", help="run experiments E1-E6, E8; figures; tables")
    p.add_argument("--calibrated", default="configs/calibrated.yaml")
    sub.add_parser("speed", help="E7: per-stage CPU timing")
    sub.add_parser("extract-tinyface", help="E9: embeddings for the TinyFace test set")
    sub.add_parser("evaluate-tinyface", help="E9: open-set experiments on TinyFace")
    sub.add_parser("paper-assets", help="numbers, tables and figures for paper/ and docs/")
    p = sub.add_parser("demo", help="enrol from one sample video, run the pipeline on another")
    p.add_argument("--demo-config", default="configs/demo.yaml")
    p.add_argument("--out", default="results/demo")
    sub.add_parser("setup", help="live demo: create .env and download the models")
    p = sub.add_parser(
        "capture", help="live demo: take photos of a person with the camera and enrol"
    )
    p.add_argument("--name", required=True, help="person's name, e.g. Waqas")
    p.add_argument("--count", type=int, help="photos to take (default FACEGATE_CAPTURE_COUNT)")
    p.add_argument("--source", help="camera index or video (default FACEGATE_CAMERA)")
    p.add_argument("--interval", type=float, default=0.8, help="seconds between photos")
    p.add_argument("--timeout", type=float, default=60.0, help="give up after this many seconds")
    p.add_argument("--replace", action="store_true", help="delete this person's old photos first")
    p.add_argument("--no-display", action="store_true", help="run without a camera window")
    sub.add_parser("enroll", help="live demo: rebuild the gallery from FACEGATE_PEOPLE_DIR")
    p = sub.add_parser("people", help="live demo: list enrolled people, or --remove NAME")
    p.add_argument("--remove", metavar="NAME")
    p = sub.add_parser("live", help="live demo: recognise people on the camera, alert on strangers")
    p.add_argument("--source", help="camera index or video (default FACEGATE_CAMERA)")
    p.add_argument("--save", help="record to this .mp4 (default FACEGATE_SAVE_VIDEO)")
    p.add_argument("--no-display", action="store_true", help="run without a camera window")

    env.load_dotenv()  # .env settings (live demo, Telegram); the shell always wins
    args = parser.parse_args(argv)
    {
        "download-models": cmd_download_models,
        "prepare": cmd_prepare,
        "extract": cmd_extract,
        "evaluate": cmd_evaluate,
        "speed": cmd_speed,
        "extract-tinyface": cmd_extract_tinyface,
        "evaluate-tinyface": cmd_evaluate_tinyface,
        "paper-assets": cmd_paper_assets,
        "demo": cmd_demo,
        "setup": cmd_setup,
        "capture": cmd_capture,
        "enroll": cmd_enroll,
        "people": cmd_people,
        "live": cmd_live,
    }[args.command](args)


if __name__ == "__main__":
    main()
