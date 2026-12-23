"""Quality scores compared in the experiments.

Every method maps a probe to one number where *higher means more reliable*:

* ``random``    - a control: random numbers. Discarding by it shows what any
                  gate achieves just by looking at fewer faces.
* ``norm``      - raw ArcFace feature norm (model-internal, no extra cost).
* ``heuristic`` - an interpretable rule: the average of standardised cues
                  (sharpness, face size, contrast, detector score, and minus
                  head turn), with no learning.
* ``learned``   - :class:`facegate.quality.LearnedQuality`, a gradient-boosted
                  regressor on all cues that predicts the genuine score.

``heuristic`` and ``learned`` are fitted on validation probes only.
"""

from __future__ import annotations

import numpy as np

from facegate.quality import LearnedQuality

# Indices into the cue matrix stored by facegate.data.extract (CUE_COLUMNS).
SHARP, EYE, BRIGHT, CONTRAST, YAW, PITCH, DET = range(7)

METHODS = ("random", "norm", "heuristic", "learned")


def cue_matrix(cues: np.ndarray, norms: np.ndarray) -> np.ndarray:
    """Full feature matrix for the learned model (feature norm first)."""
    return np.hstack([norms[:, None], cues]).astype(np.float32)


class QualityScorer:
    """Fit the trainable quality methods on validation data, score any probes."""

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.learned = LearnedQuality(random_state=seed)

    def fit(self, cues: np.ndarray, norms: np.ndarray, genuine: np.ndarray) -> QualityScorer:
        """``genuine``: similarity of each validation mated probe to its own template."""
        self.mean = cues.mean(0)
        self.std = cues.std(0) + 1e-6
        self.learned.fit(cue_matrix(cues, norms), genuine)
        return self

    def heuristic(self, cues: np.ndarray) -> np.ndarray:
        z = (cues - self.mean) / self.std
        return (z[:, SHARP] + z[:, EYE] + z[:, CONTRAST] + z[:, DET] - z[:, YAW]) / 5.0

    def score(self, method: str, cues: np.ndarray, norms: np.ndarray) -> np.ndarray:
        if method == "random":
            return np.random.default_rng(self.seed).random(len(cues))
        if method == "norm":
            return norms.astype(np.float64)
        if method == "heuristic":
            return self.heuristic(cues)
        if method == "learned":
            return self.learned.predict(cue_matrix(cues, norms)).astype(np.float64)
        raise ValueError(f"unknown quality method {method!r}")
