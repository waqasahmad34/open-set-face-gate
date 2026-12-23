"""Open-set identification metrics.

Terminology follows ISO/IEC 19795-1 and the NIST face recognition reports:

* A **mated** probe belongs to an enrolled person; a **non-mated** probe does not.
* **FPIR** (false positive identification rate): share of non-mated probes
  whose best score reaches the threshold, i.e. strangers accepted as someone.
* **FNIR** (false negative identification rate): share of mated probes that are
  *not* correctly identified, either because the best score is below the
  threshold (a *false alert* in this project's language) or because the best
  match is the wrong person (*misidentification*).
* **DIR** = 1 - FNIR (detection and identification rate). "DIR @ FPIR = 1%"
  is DIR at the threshold where 1% of strangers are accepted.

For gated systems every rate is computed over the faces that *passed* the
gate, and the share that passed (the **coverage**) is reported next to it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score


@dataclass
class ProbeScores:
    """Matching results for a set of probes against one gallery."""

    best_score: np.ndarray  # (N,) highest cosine similarity to any template
    correct_id: np.ndarray  # (N,) bool: top-1 identity is right (False for non-mated)
    mated: np.ndarray  # (N,) bool

    def subset(self, mask: np.ndarray) -> ProbeScores:
        return ProbeScores(self.best_score[mask], self.correct_id[mask], self.mated[mask])


def tau_for_fpir(nonmated_scores: np.ndarray, target_fpir: float) -> float:
    """Smallest threshold at which at most ``target_fpir`` of non-mated scores pass."""
    if len(nonmated_scores) == 0:
        raise ValueError("no non-mated scores to calibrate on")
    return float(np.quantile(nonmated_scores, 1.0 - target_fpir, method="higher")) + 1e-6


def rates_at(ps: ProbeScores, tau: float) -> dict[str, float]:
    """All error rates at one threshold."""
    m, nm = ps.mated, ~ps.mated
    accepted = ps.best_score >= tau
    n_m, n_nm = max(int(m.sum()), 1), max(int(nm.sum()), 1)
    false_alert = float((m & ~accepted).sum() / n_m)  # known person called unknown
    misid = float((m & accepted & ~ps.correct_id).sum() / n_m)  # known person, wrong name
    return {
        "fpir": float((nm & accepted).sum() / n_nm),
        "fnir": false_alert + misid,
        "false_alert_rate": false_alert,
        "misid_rate": misid,
        "dir": 1.0 - (false_alert + misid),
        "n_mated": int(m.sum()),
        "n_nonmated": int(nm.sum()),
    }


def fnir_at_fpir(ps: ProbeScores, target_fpir: float) -> float:
    """Threshold-free summary: FNIR when tau is set on these probes for ``target_fpir``."""
    tau = tau_for_fpir(ps.best_score[~ps.mated], target_fpir)
    return rates_at(ps, tau)["fnir"]


def auroc_known_vs_unknown(ps: ProbeScores) -> float:
    """How well the best score separates mated from non-mated probes (1 = perfect)."""
    return float(roc_auc_score(ps.mated.astype(int), ps.best_score))


def det_curve(ps: ProbeScores, n_points: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """(FPIR, FNIR) pairs over a sweep of thresholds (for DET plots)."""
    taus = np.quantile(ps.best_score, np.linspace(0, 1, n_points))
    pairs = np.array([[rates_at(ps, t)["fpir"], rates_at(ps, t)["fnir"]] for t in taus])
    return pairs[:, 0], pairs[:, 1]


def error_vs_discard(
    ps: ProbeScores, quality: np.ndarray, tau: float, fractions: np.ndarray
) -> dict[str, np.ndarray]:
    """Error-versus-discard characteristic (EDC).

    For each discard fraction, the lowest-quality probes are removed and the
    error rates are recomputed on the rest at the *fixed* threshold ``tau``.
    A useful quality measure makes the curves fall; a useless one keeps them
    flat (equivalent to discarding at random).
    """
    order = np.argsort(quality, kind="stable")  # lowest quality first
    out: dict[str, list[float]] = {"fraction": [], "fnir": [], "fpir": [], "false_alert_rate": []}
    for f in fractions:
        keep = np.ones(len(quality), bool)
        keep[order[: int(round(f * len(quality)))]] = False
        r = rates_at(ps.subset(keep), tau)
        out["fraction"].append(float(f))
        for key in ("fnir", "fpir", "false_alert_rate"):
            out[key].append(r[key])
    return {k: np.array(v) for k, v in out.items()}
