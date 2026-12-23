"""Controlled image degradations that imitate real camera problems.

Each degradation is applied to the *full image before detection*, as a camera
would produce it, so the detector, the alignment and the quality cues all see
the damaged image. Severity levels 1 (mild) to 3 (strong) are chosen so that
level 3 is still a plausible surveillance frame, not a destroyed image.

All randomness comes from an explicit ``numpy.random.Generator`` so every
experiment can be reproduced from its seed.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

TYPES = ("gaussian_blur", "motion_blur", "low_resolution", "jpeg", "low_light", "occlusion")


@dataclass(frozen=True)
class Degradation:
    """A degradation type and severity; ``kind="clean"`` means unchanged."""

    kind: str = "clean"
    severity: int = 0
    seed: int = 0  # for the random parts (noise, occluder position, blur angle)

    @property
    def label(self) -> str:
        return "clean" if self.kind == "clean" else f"{self.kind}_{self.severity}"


def _gaussian_blur(img: np.ndarray, s: int, rng: np.random.Generator) -> np.ndarray:
    sigma = {1: 1.5, 2: 3.0, 3: 5.0}[s]  # defocus, in pixels of a 250 px image
    return cv2.GaussianBlur(img, (0, 0), sigma)


def _motion_blur(img: np.ndarray, s: int, rng: np.random.Generator) -> np.ndarray:
    length = {1: 7, 2: 13, 3: 21}[s]  # pixels moved during exposure
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2, :] = 1.0
    angle = float(rng.uniform(0, 180))
    rot = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (length, length))
    kernel /= kernel.sum()
    return cv2.filter2D(img, -1, kernel)


def _low_resolution(img: np.ndarray, s: int, rng: np.random.Generator) -> np.ndarray:
    factor = {1: 3, 2: 5, 3: 8}[s]  # LFW face ~100 px wide -> ~33 / 20 / 12 px
    h, w = img.shape[:2]
    small = cv2.resize(
        img, (max(1, w // factor), max(1, h // factor)), interpolation=cv2.INTER_AREA
    )
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _jpeg(img: np.ndarray, s: int, rng: np.random.Generator) -> np.ndarray:
    quality = {1: 20, 2: 10, 3: 5}[s]
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else img


def _low_light(img: np.ndarray, s: int, rng: np.random.Generator) -> np.ndarray:
    # Darken with a gamma curve, then add sensor noise that grows in the dark.
    gain, noise = {1: (0.45, 4.0), 2: (0.25, 7.0), 3: (0.12, 10.0)}[s]
    dark = img.astype(np.float32) * gain
    dark += rng.normal(0.0, noise, img.shape).astype(np.float32)
    return np.clip(dark, 0, 255).astype(np.uint8)


def _occlusion(img: np.ndarray, s: int, rng: np.random.Generator) -> np.ndarray:
    # A grey bar over the central face region (like a scarf, hand or mask).
    h, w = img.shape[:2]
    frac = {1: 0.15, 2: 0.25, 3: 0.35}[s]  # fraction of image height covered
    bar_h = int(h * frac)
    # LFW faces are centred; cover either the eyes or the mouth area.
    centre_y = int(h * (0.42 if rng.random() < 0.5 else 0.62))
    y0 = int(np.clip(centre_y - bar_h // 2, 0, h - bar_h))
    out = img.copy()
    out[y0 : y0 + bar_h, int(w * 0.25) : int(w * 0.75)] = 110
    return out


_FUNCS = {
    "gaussian_blur": _gaussian_blur,
    "motion_blur": _motion_blur,
    "low_resolution": _low_resolution,
    "jpeg": _jpeg,
    "low_light": _low_light,
    "occlusion": _occlusion,
}


def apply(img: np.ndarray, deg: Degradation) -> np.ndarray:
    """Return a degraded copy of ``img`` (unchanged for ``clean``)."""
    if deg.kind == "clean":
        return img
    rng = np.random.default_rng(deg.seed)
    return _FUNCS[deg.kind](img, deg.severity, rng)


def random_variants(n: int, rng: np.random.Generator) -> list[Degradation]:
    """``n`` variants for one image: the clean image plus n-1 random degradations."""
    variants = [Degradation()]
    for _ in range(n - 1):
        variants.append(
            Degradation(
                kind=str(rng.choice(TYPES)),
                severity=int(rng.integers(1, 4)),
                seed=int(rng.integers(0, 2**31 - 1)),
            )
        )
    return variants
