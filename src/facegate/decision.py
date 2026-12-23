"""The open-set decision rule with a quality gate.

Closed-set recognition always answers "which enrolled person is this?".
Open-set recognition must also be able to answer "none of them". The standard
rule is a threshold on the best gallery score. This project adds a third
answer for faces that are too poor to judge.
"""

from __future__ import annotations

from enum import StrEnum

import numpy as np


class Outcome(StrEnum):
    KNOWN = "known"  # good face, best score >= tau
    UNKNOWN = "unknown"  # good face, best score < tau
    LOW_QUALITY = "low_quality"  # face failed the quality gate: no verdict


def decide(best_score: float, tau: float, passed_gate: bool = True) -> Outcome:
    """Three-way decision for one face."""
    if not passed_gate:
        return Outcome.LOW_QUALITY
    return Outcome.KNOWN if best_score >= tau else Outcome.UNKNOWN


def decide_batch(
    best_scores: np.ndarray, tau: float, passed_gate: np.ndarray | None = None
) -> np.ndarray:
    """Vectorised :func:`decide`; returns an array of Outcome values (as str)."""
    out = np.where(best_scores >= tau, Outcome.KNOWN.value, Outcome.UNKNOWN.value).astype(object)
    if passed_gate is not None:
        out[~passed_gate] = Outcome.LOW_QUALITY.value
    return out
