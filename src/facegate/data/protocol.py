"""Open-set evaluation protocol on LFW.

LFW (Huang et al., 2007) has 13,233 images of 5,749 people; most people have a
single image. We turn it into an open-set identification benchmark:

* **Known people**: identities with at least ``min_images_known`` images.
  For each, ``gallery_per_id`` images are enrolled and up to
  ``max_probes_per_id`` other images are used as *mated* probes.
* **Unknown people**: all other identities. One image each is used as a
  *non-mated* probe; these people are never enrolled.
* **Validation / test split by identity**: known and unknown identities are
  each split in half. Thresholds and the learned quality model are fitted on
  validation identities only; all reported numbers use test identities.
  No person appears in both halves, so nothing about a test person is seen
  during calibration.

The gallery holds every known identity (validation and test), as a deployed
system would.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass
class Sample:
    path: str  # relative to the dataset root
    identity: str
    role: str  # "gallery" | "probe"
    split: str  # "val" | "test" ("both" for gallery images)
    mated: bool  # True if the identity is enrolled


def scan_lfw(root: str | Path) -> dict[str, list[str]]:
    """Map identity -> sorted image paths (relative to ``root``)."""
    root = Path(root)
    people: dict[str, list[str]] = {}
    for person in sorted(p for p in root.iterdir() if p.is_dir()):
        images = sorted(str(p.relative_to(root)) for p in person.glob("*.jpg"))
        if images:
            people[person.name] = images
    if not people:
        raise FileNotFoundError(f"No LFW identity folders found under {root}")
    return people


def build_protocol(
    people: dict[str, list[str]],
    min_images_known: int = 4,
    gallery_per_id: int = 2,
    max_probes_per_id: int = 6,
    n_unknown: int | None = None,
    seed: int = 0,
) -> list[Sample]:
    """Create the list of gallery and probe samples (deterministic for a seed)."""
    rng = np.random.default_rng(seed)
    names = sorted(people)
    known = [n for n in names if len(people[n]) >= min_images_known]
    unknown = [n for n in names if len(people[n]) < min_images_known]

    rng.shuffle(known)
    rng.shuffle(unknown)
    if n_unknown is not None:
        unknown = unknown[:n_unknown]
    known_split = {n: ("val" if i < len(known) // 2 else "test") for i, n in enumerate(known)}
    unknown_split = {n: ("val" if i < len(unknown) // 2 else "test") for i, n in enumerate(unknown)}

    samples: list[Sample] = []
    for name in sorted(known):
        images = list(people[name])
        rng.shuffle(images)
        for path in images[:gallery_per_id]:
            samples.append(Sample(path, name, "gallery", "both", True))
        for path in images[gallery_per_id : gallery_per_id + max_probes_per_id]:
            samples.append(Sample(path, name, "probe", known_split[name], True))
    for name in sorted(unknown):
        path = people[name][int(rng.integers(len(people[name])))]
        samples.append(Sample(path, name, "probe", unknown_split[name], False))
    return samples


def save_protocol(samples: list[Sample], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps([asdict(s) for s in samples], indent=0))


def load_protocol(path: str | Path) -> list[Sample]:
    return [Sample(**d) for d in json.loads(Path(path).read_text())]


def summarize(samples: list[Sample]) -> dict:
    """Counts used in the report's data table."""

    def count(**cond):
        return sum(all(getattr(s, k) == v for k, v in cond.items()) for s in samples)

    return {
        "gallery_identities": len({s.identity for s in samples if s.role == "gallery"}),
        "gallery_images": count(role="gallery"),
        "val_mated_probes": count(role="probe", split="val", mated=True),
        "val_nonmated_probes": count(role="probe", split="val", mated=False),
        "test_mated_probes": count(role="probe", split="test", mated=True),
        "test_nonmated_probes": count(role="probe", split="test", mated=False),
    }
