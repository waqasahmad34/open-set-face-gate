"""Identity embeddings with ArcFace (ONNX).

An embedding is a 512-number vector. ArcFace is trained with an additive
angular margin, so faces of the same person end up at a small angle to each
other; comparing L2-normalised embeddings with a dot product (cosine
similarity) is therefore the natural matching rule.

We also keep the *unnormalised* vector length. Several works (e.g. MagFace,
AdaFace) observe that this feature norm grows with image quality, which makes
it a free, model-internal quality signal used by :mod:`facegate.quality`.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

# Silence a harmless warning about the batch dimension declared in the ONNX file.
ort.set_default_logger_severity(3)


class ArcFaceEmbedder:
    """Compute embeddings for aligned 112x112 BGR face crops.

    Args:
        model_file: path to an ArcFace ONNX model (e.g. ``w600k_r50.onnx``).
        name: short label used in result tables (e.g. ``"r50"``).
    """

    def __init__(
        self, model_file: str | Path, name: str = "arcface", threads: int | None = None
    ) -> None:
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(model_file), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.name = name

    def embed_raw(self, crops_bgr: list[np.ndarray] | np.ndarray) -> np.ndarray:
        """Return raw (unnormalised) embeddings, shape (N, 512)."""
        if isinstance(crops_bgr, np.ndarray) and crops_bgr.ndim == 3:
            crops_bgr = [crops_bgr]
        # ArcFace expects RGB normalised to [-1, 1].
        blob = cv2.dnn.blobFromImages(
            list(crops_bgr), 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True
        )
        return self.session.run(None, {self.input_name: blob})[0].astype(np.float32)

    def embed(self, crops_bgr: list[np.ndarray] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (L2-normalised embeddings (N, 512), feature norms (N,))."""
        raw = self.embed_raw(crops_bgr)
        norms = np.linalg.norm(raw, axis=1)
        return raw / np.maximum(norms[:, None], 1e-12), norms
