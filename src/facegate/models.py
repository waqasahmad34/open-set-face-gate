"""Download and locate the pretrained ONNX models.

All models come from the official InsightFace GitHub releases. Each archive is
checked against a pinned SHA-256 so that results are reproducible and a
corrupted or changed download is detected instead of silently used.
"""

from __future__ import annotations

import hashlib
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path

import requests
from tqdm import tqdm

# Default location for downloaded models; override with FACEGATE_MODELS.
DEFAULT_MODEL_DIR = Path(os.environ.get("FACEGATE_MODELS", "models"))

RELEASE_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/{name}.zip"


@dataclass(frozen=True)
class ModelPack:
    """An InsightFace model archive and the files we use from it."""

    name: str
    sha256: str
    files: dict[str, str]  # role -> file name inside the archive


PACKS: dict[str, ModelPack] = {
    # ResNet-50 ArcFace trained on WebFace600K + SCRFD-10G detector.
    "buffalo_l": ModelPack(
        name="buffalo_l",
        sha256="80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f",
        files={"detector": "det_10g.onnx", "recognizer": "w600k_r50.onnx"},
    ),
    # MobileFaceNet ArcFace trained on WebFace600K + SCRFD-500M detector.
    "buffalo_s": ModelPack(
        name="buffalo_s",
        sha256="d85a87f503f691807cd8bb97128bdf7a0660326cd9cd02657127fa978bab8b5e",
        files={"detector": "det_500m.onnx", "recognizer": "w600k_mbf.onnx"},
    ),
}


def _sha256(path: Path) -> str:
    """Return the hex SHA-256 of a file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_pack(name: str, model_dir: Path = DEFAULT_MODEL_DIR) -> Path:
    """Download and unpack a model pack if it is not present yet.

    Returns the folder that holds the pack's ONNX files.
    """
    pack = PACKS[name]
    target = model_dir / pack.name
    if all((target / f).exists() for f in pack.files.values()):
        return target

    model_dir.mkdir(parents=True, exist_ok=True)
    archive = model_dir / f"{pack.name}.zip"
    if not archive.exists() or _sha256(archive) != pack.sha256:
        url = RELEASE_URL.format(name=pack.name)
        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length", 0))
            with (
                archive.open("wb") as out,
                tqdm(total=total, unit="B", unit_scale=True, desc=f"download {pack.name}") as bar,
            ):
                for chunk in response.iter_content(1 << 20):
                    out.write(chunk)
                    bar.update(len(chunk))

    actual = _sha256(archive)
    if actual != pack.sha256:
        raise RuntimeError(f"{archive}: checksum {actual} does not match {pack.sha256}")

    with zipfile.ZipFile(archive) as zf:
        # Some archives hold the files at the top level, others in a sub-folder;
        # extract only the files we need, flattened into `target`.
        target.mkdir(parents=True, exist_ok=True)
        for member in zf.namelist():
            base = Path(member).name
            if base in pack.files.values():
                (target / base).write_bytes(zf.read(member))
    return target


def model_path(pack: str, role: str, model_dir: Path = DEFAULT_MODEL_DIR) -> Path:
    """Path to one ONNX file of a pack (downloads the pack on first use)."""
    folder = download_pack(pack, model_dir)
    return folder / PACKS[pack].files[role]
