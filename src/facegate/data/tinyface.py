"""Open-set protocol on TinyFace (real low-resolution faces).

TinyFace (Cheng, Zhu and Gong, ACCV 2018) contains face crops of about 20x16
pixels collected from the web under uncontrolled conditions. Its test set has
2,569 identities with mated ``Gallery_Match`` and ``Probe`` images (file names
``<PersonID>_<ImageName>.jpg``).

The official benchmark is closed-set. We make it open-set the same way as LFW:

* identities are shuffled and split in half: **enrolled** and **not enrolled**;
* the enrolled half's ``Gallery_Match`` images form the gallery;
* every ``Probe`` image is a probe, mated if its person is enrolled;
* probe identities are split again into validation and test halves.

The 153k ``Gallery_Distractor`` images are not used (they would only enlarge
the gallery, which is not the question studied here).

The crops are tiny, so before detection they are upscaled 4x (bicubic) and
padded; SCRFD then finds landmarks on most of them and the normal alignment is
used. Crops where no face is found count as failures to acquire, exactly as on LFW.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

UPSCALE = 4  # bicubic upscaling factor applied before detection
PAD = 32  # border (pixels, after upscaling) so faces touching the edge are found


def _person(file_name: str) -> str:
    return file_name.split("_", 1)[0]


def build_tinyface_items(root: str | Path, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """Return (gallery items, probe items) for :func:`facegate.data.extract.extract`."""
    root = Path(root)
    gallery_files = sorted(p.name for p in (root / "Testing_Set" / "Gallery_Match").glob("*.jpg"))
    probe_files = sorted(p.name for p in (root / "Testing_Set" / "Probe").glob("*.jpg"))
    if not gallery_files or not probe_files:
        raise FileNotFoundError(f"TinyFace Testing_Set not found under {root}")

    rng = np.random.default_rng(seed)
    people = sorted({_person(f) for f in probe_files} | {_person(f) for f in gallery_files})
    rng.shuffle(people)
    enrolled = set(people[: len(people) // 2])
    # Split identities for validation/test independently of enrolment.
    order = list(people)
    rng.shuffle(order)
    split = {p: ("val" if i < len(order) // 2 else "test") for i, p in enumerate(order)}

    clean = {"kind": "clean", "severity": 0, "seed": 0}
    common = {"variant": 0, "label": "clean", "degradation": clean, "upscale": UPSCALE}
    gallery = [
        {
            "path": f"Testing_Set/Gallery_Match/{f}",
            "identity": _person(f),
            "role": "gallery",
            "split": "both",
            "mated": True,
            **common,
        }
        for f in gallery_files
        if _person(f) in enrolled
    ]
    probes = [
        {
            "path": f"Testing_Set/Probe/{f}",
            "identity": _person(f),
            "role": "probe",
            "split": split[_person(f)],
            "mated": _person(f) in enrolled,
            **common,
        }
        for f in probe_files
    ]
    return gallery, probes
