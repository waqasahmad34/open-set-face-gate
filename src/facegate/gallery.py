"""Enrolled identities (the gallery) and cosine matching."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class Gallery:
    """Holds one template per enrolled identity.

    A template is the L2-normalised mean of that person's enrolment
    embeddings. Averaging several images gives a more stable template than any
    single photo.
    """

    def __init__(self) -> None:
        self.names: list[str] = []
        self.templates = np.zeros((0, 512), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.names)

    def enroll(self, name: str, embeddings: np.ndarray) -> None:
        """Add (or replace) an identity from one or more normalised embeddings."""
        template = np.atleast_2d(embeddings).mean(axis=0)
        template /= max(float(np.linalg.norm(template)), 1e-12)
        if name in self.names:
            self.templates[self.names.index(name)] = template
        else:
            self.names.append(name)
            self.templates = np.vstack([self.templates, template[None].astype(np.float32)])

    def scores(self, embeddings: np.ndarray) -> np.ndarray:
        """Cosine similarity of each probe (rows) to each identity (columns)."""
        return np.atleast_2d(embeddings) @ self.templates.T

    def match(self, embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Best identity index and its score for each probe."""
        s = self.scores(embeddings)
        best = s.argmax(axis=1)
        return best, s[np.arange(len(best)), best]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        np.save(path.with_suffix(".npy"), self.templates)
        path.with_suffix(".json").write_text(json.dumps(self.names, indent=1))

    @classmethod
    def load(cls, path: str | Path) -> Gallery:
        path = Path(path)
        gallery = cls()
        gallery.templates = np.load(path.with_suffix(".npy"))
        gallery.names = json.loads(path.with_suffix(".json").read_text())
        return gallery
