"""Face alignment to the standard ArcFace 112x112 crop.

ArcFace models are trained on faces whose 5 landmarks sit at fixed positions.
We estimate a similarity transform (rotation, uniform scale, translation) that
maps the detected landmarks onto that template and warp the image with it.
"""

from __future__ import annotations

import cv2
import numpy as np

# Reference landmark positions for a 112x112 crop (InsightFace convention):
# left eye, right eye, nose tip, left mouth corner, right mouth corner.
ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares similarity transform (Umeyama, 1991) mapping src -> dst.

    Returns a 2x3 matrix usable with ``cv2.warpAffine``.
    """
    src = src.astype(np.float64)
    dst = dst.astype(np.float64)
    src_mean, dst_mean = src.mean(0), dst.mean(0)
    src_c, dst_c = src - src_mean, dst - dst_mean
    cov = dst_c.T @ src_c / len(src)
    U, S, Vt = np.linalg.svd(cov)
    d = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:  # avoid a reflection
        d[1, 1] = -1
    R = U @ d @ Vt
    scale = np.trace(np.diag(S) @ d) / src_c.var(0).sum()
    t = dst_mean - scale * R @ src_mean
    return np.hstack([scale * R, t[:, None]]).astype(np.float32)


def align_face(image_bgr: np.ndarray, kps: np.ndarray, size: int = 112) -> np.ndarray:
    """Warp a face to the ``size`` x ``size`` ArcFace crop using its 5 landmarks."""
    template = ARCFACE_TEMPLATE * (size / 112.0)
    M = similarity_transform(kps, template)
    return cv2.warpAffine(image_bgr, M, (size, size), borderValue=0.0)


def crop_with_margin(image_bgr: np.ndarray, bbox: np.ndarray, margin: float = 0.3) -> np.ndarray:
    """Cut out a face box plus ``margin`` (fraction of its longer side) on every side.

    The margin leaves enough context to detect the face again when enrolling.
    """
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox)
    pad = margin * max(x2 - x1, y2 - y1)
    top, bottom = max(0, int(y1 - pad)), min(h, int(y2 + pad))
    left, right = max(0, int(x1 - pad)), min(w, int(x2 + pad))
    return image_bgr[top:bottom, left:right].copy()


def center_crop_resize(image_bgr: np.ndarray, size: int = 112) -> np.ndarray:
    """Fallback for already-cropped faces without landmarks (e.g. TinyFace).

    Takes the largest centred square and resizes it to ``size``.
    """
    h, w = image_bgr.shape[:2]
    side = min(h, w)
    y0, x0 = (h - side) // 2, (w - side) // 2
    square = image_bgr[y0 : y0 + side, x0 : x0 + side]
    return cv2.resize(square, (size, size), interpolation=cv2.INTER_CUBIC)
