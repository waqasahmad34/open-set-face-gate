"""All offline experiments, run from the cached embeddings.

Experiments (numbering matches the report):

    E1  clean baseline per backbone
    E2  effect of each degradation type and severity
    E3  does each quality score predict recognition errors? (error vs discard)
    E4  main result: gated vs ungated open-set recognition on mixed-quality probes
    E5  backbone ablation (E4 repeated for each backbone; reported together)
    E6  tracked alerts vs single-frame alerts (simulated camera passes)
    E7  speed of each stage on CPU (see facegate.eval.speed)
    E8  which cues the learned quality model relies on

Every threshold is chosen on validation identities and then frozen; every
reported number is measured on disjoint test identities.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance

from facegate.data.extract import CUE_COLUMNS, load_cache
from facegate.decision import Outcome
from facegate.eval import metrics as M
from facegate.eval.quality_scores import METHODS, QualityScorer, cue_matrix
from facegate.gallery import Gallery
from facegate.track import AlertPolicy, Track

TARGET_FPIRS = (0.01, 0.001)  # operating points reported in tables
MAIN_FPIR = 0.01  # operating point used for calibration in E2-E6
REJECT_RATES = (0.1, 0.2, 0.3)  # validation reject rates for the gate
MAIN_REJECT = 0.2


@dataclass
class ProbeSet:
    """Probe rows of one cache, with everything needed for scoring."""

    items: list[dict]
    detected: np.ndarray
    cues: np.ndarray
    split: np.ndarray
    mated: np.ndarray
    identity: np.ndarray
    variant: np.ndarray
    label: np.ndarray  # degradation label, e.g. "clean", "jpeg_2"


def _probe_set(cache: dict) -> ProbeSet:
    items = cache["items"]
    return ProbeSet(
        items=items,
        detected=cache["detected"],
        cues=cache["cues"],
        split=np.array([it["split"] for it in items]),
        mated=np.array([it["mated"] for it in items]),
        identity=np.array([it["identity"] for it in items]),
        variant=np.array([it.get("variant", 0) for it in items]),
        label=np.array([it["label"] for it in items]),
    )


def build_gallery(gallery_cache: dict, model: str) -> Gallery:
    """One template per identity from its clean, detected enrolment images."""
    g = Gallery()
    ids = np.array([it["identity"] for it in gallery_cache["items"]])
    emb = gallery_cache[f"emb_{model}"]
    ok = gallery_cache["detected"]
    for name in sorted(set(ids[ok])):
        g.enroll(name, emb[ok & (ids == name)])
    return g


def score_probes(cache: dict, ps: ProbeSet, gallery: Gallery, model: str):
    """Best score, top-1 correctness and genuine score for every probe row."""
    emb = cache[f"emb_{model}"]
    best_idx, best = gallery.match(emb)
    names = np.array(gallery.names)
    correct = ps.mated & (names[best_idx] == ps.identity)
    genuine = np.full(len(ps.items), np.nan, np.float32)
    lookup = {n: i for i, n in enumerate(gallery.names)}
    rows = np.flatnonzero(ps.mated)
    cols = np.array([lookup.get(n, -1) for n in ps.identity[rows]])
    valid = cols >= 0
    genuine[rows[valid]] = np.einsum("ij,ij->i", emb[rows[valid]], gallery.templates[cols[valid]])
    return M.ProbeScores(best.astype(np.float64), correct, ps.mated.copy()), genuine


# ---------------------------------------------------------------------------- E1


def e1_clean_baseline(probes: dict, ps: ProbeSet, galleries: dict) -> dict:
    out = {}
    mask = ps.detected & (ps.split == "test") & (ps.label == "clean")
    vmask = ps.detected & (ps.split == "val") & (ps.label == "clean")
    for model, gallery in galleries.items():
        scores, _ = score_probes(probes, ps, gallery, model)
        test, val = scores.subset(mask), scores.subset(vmask)
        row = {
            "auroc": M.auroc_known_vs_unknown(test),
            "rank1_accuracy": float(test.correct_id[test.mated].mean()),
        }
        for f in TARGET_FPIRS:
            tau = M.tau_for_fpir(val.best_score[~val.mated], f)
            r = M.rates_at(test, tau)
            row[f"tau@{f}"] = tau
            row[f"test_fpir@{f}"] = r["fpir"]
            row[f"test_dir@{f}"] = r["dir"]
        out[model] = row
    return out


# ---------------------------------------------------------------------------- E2


def e2_degradations(sweep: dict, probes: dict, ps_probes: ProbeSet, galleries: dict) -> dict:
    """FNIR / FPIR per degradation at the clean-calibrated threshold."""
    ps = _probe_set(sweep)
    out: dict = {}
    for model, gallery in galleries.items():
        clean_val, _ = score_probes(probes, ps_probes, gallery, model)
        vmask = ps_probes.detected & (ps_probes.split == "val") & (ps_probes.label == "clean")
        tau = M.tau_for_fpir(clean_val.best_score[vmask & ~ps_probes.mated], MAIN_FPIR)
        scores, _ = score_probes(sweep, ps, gallery, model)
        rows = {}
        for label in sorted(set(ps.label)):
            sel = ps.label == label
            det_rate = float(ps.detected[sel].mean())
            r = M.rates_at(scores.subset(sel & ps.detected), tau)
            rows[label] = {"detection_rate": det_rate, **r}
        out[model] = {"tau": tau, "rows": rows}
    return out


# ------------------------------------------------------------------- E3, E4, E5


def _fit_scorer(
    cache: dict, ps: ProbeSet, model: str, genuine: np.ndarray, seed: int
) -> QualityScorer:
    fit_mask = ps.detected & (ps.split == "val") & ps.mated & ~np.isnan(genuine)
    return QualityScorer(seed).fit(
        ps.cues[fit_mask], cache[f"norm_{model}"][fit_mask], genuine[fit_mask]
    )


def gated_operating_point(
    scores: M.ProbeScores,
    quality: np.ndarray,
    val: np.ndarray,
    test: np.ndarray,
    reject_rate: float,
    target_fpir: float,
) -> dict:
    """Calibrate a gate + threshold on validation rows, evaluate on test rows.

    1. ``q_min``: the validation quality quantile that rejects ``reject_rate``.
    2. ``tau``: on validation probes that *pass* the gate, the threshold giving
       ``target_fpir``.
    3. Apply both, unchanged, to the test rows.
    """
    q_min = float(np.quantile(quality[val], reject_rate)) if reject_rate > 0 else -np.inf
    v_pass = val & (quality >= q_min)
    tau = M.tau_for_fpir(scores.best_score[v_pass & ~scores.mated], target_fpir)
    t_pass = test & (quality >= q_min)
    r = M.rates_at(scores.subset(t_pass), tau)
    r.update(
        {
            "q_min": q_min,
            "tau": tau,
            "coverage": float(t_pass.sum() / max(test.sum(), 1)),
            "coverage_mated": float(
                (t_pass & scores.mated).sum() / max((test & scores.mated).sum(), 1)
            ),
            "coverage_nonmated": float(
                (t_pass & ~scores.mated).sum() / max((test & ~scores.mated).sum(), 1)
            ),
        }
    )
    return r


def e3_e4_quality(
    probes: dict, ps: ProbeSet, galleries: dict, seed: int, out_dir: Path
) -> tuple[dict, dict, dict]:
    """Quality validity (E3), gated operating points (E4/E5), cue importance (E8)."""
    e3, e4, e8 = {}, {}, {}
    val = ps.detected & (ps.split == "val")
    test = ps.detected & (ps.split == "test")
    fractions = np.linspace(0, 0.5, 26)
    for model, gallery in galleries.items():
        scores, genuine = score_probes(probes, ps, gallery, model)
        norms = probes[f"norm_{model}"]
        scorer = _fit_scorer(probes, ps, model, genuine, seed)
        joblib.dump(scorer.learned.model, out_dir / f"quality_model_{model}.joblib")

        # Threshold for EDC curves: calibrated on validation without a gate.
        tau0 = M.tau_for_fpir(scores.best_score[val & ~scores.mated], MAIN_FPIR)
        e3[model] = {"tau": tau0, "methods": {}}
        e4[model] = {
            "no_gate": gated_operating_point(
                scores, np.zeros(len(ps.items)), val, test, 0.0, MAIN_FPIR
            )
        }
        for method in METHODS:
            q = scorer.score(method, ps.cues, norms)
            tmask = test & ps.mated & ~np.isnan(genuine)
            rho = float(spearmanr(q[tmask], genuine[tmask]).statistic)
            edc = M.error_vs_discard(scores.subset(test), q[test], tau0, fractions)
            e3[model]["methods"][method] = {
                "spearman_vs_genuine": rho,
                **{k: v.tolist() for k, v in edc.items()},
            }
            e4[model][method] = {
                f"reject_{r}": gated_operating_point(scores, q, val, test, r, MAIN_FPIR)
                for r in REJECT_RATES
            }

        # E8: permutation importance of each cue for the learned model (test mated rows).
        X = cue_matrix(ps.cues, norms)
        tmask = test & ps.mated & ~np.isnan(genuine)
        imp = permutation_importance(
            scorer.learned.model, X[tmask], genuine[tmask], n_repeats=5, random_state=seed
        )
        names = ["feature_norm", *CUE_COLUMNS]
        e8[model] = {n: float(v) for n, v in zip(names, imp.importances_mean, strict=True)}
    return e3, e4, e8


# ---------------------------------------------------------------------------- E6


def simulate_passes(
    ps: ProbeSet,
    verdicts: np.ndarray,
    quality_ok: np.ndarray,
    identity_rows: dict[str, np.ndarray],
    n_frames: int,
    persistence: float,
    passes_per_id: int,
    policy: AlertPolicy,
    rng: np.random.Generator,
) -> list[dict]:
    """Simulate people walking past a camera.

    Each *pass* is ``n_frames`` frames of one person. A frame is one of that
    person's processed (image, degradation) rows. With probability
    ``persistence`` the next frame reuses the previous row, which imitates the
    strong correlation between neighbouring video frames.
    """
    results = []
    for name, rows in identity_rows.items():
        for _ in range(passes_per_id):
            track = Track(track_id=0, bbox=np.zeros(4))
            current = rows[rng.integers(len(rows))]
            first_alert = None
            for f in range(n_frames):
                if f and rng.random() >= persistence:
                    current = rows[rng.integers(len(rows))]
                if not quality_ok[current]:
                    outcome = Outcome.LOW_QUALITY
                else:
                    outcome = Outcome(verdicts[current])
                if policy.observe(track, outcome, f) and first_alert is None:
                    first_alert = f
            results.append(
                {
                    "identity": name,
                    "mated": bool(ps.mated[rows[0]]),
                    "alerted": first_alert is not None,
                    "first_alert": first_alert,
                }
            )
    return results


def e6_tracking(
    probes: dict,
    ps: ProbeSet,
    galleries: dict,
    e4: dict,
    seed: int,
    n_frames: int = 30,
    persistence: float = 0.7,
    passes_per_id: int = 5,
) -> dict:
    """False alerts on known people and detection of strangers, per alert policy."""
    out = {}
    test = ps.detected & (ps.split == "test")
    for model, gallery in galleries.items():
        scores, genuine = score_probes(probes, ps, gallery, model)
        scorer = _fit_scorer(probes, ps, model, genuine, seed)
        q = scorer.score("learned", ps.cues, probes[f"norm_{model}"])
        identity_rows: dict[str, np.ndarray] = {}
        for name in sorted(set(ps.identity[test])):
            identity_rows[name] = np.flatnonzero(test & (ps.identity == name))

        configs = {}
        for gate in (False, True):
            op = e4[model]["learned"][f"reject_{MAIN_REJECT}"] if gate else e4[model]["no_gate"]
            tau, q_min = op["tau"], op["q_min"]
            verdicts = np.where(
                scores.best_score >= tau, Outcome.KNOWN.value, Outcome.UNKNOWN.value
            )
            ok = q >= q_min if gate else np.ones(len(q), bool)
            for n_req in (1, 3, 5):
                rng = np.random.default_rng(seed)
                passes = simulate_passes(
                    ps,
                    verdicts,
                    ok,
                    identity_rows,
                    n_frames,
                    persistence,
                    passes_per_id,
                    AlertPolicy(min_unknown_frames=n_req, cooldown_frames=10**9),
                    rng,
                )
                known = [p for p in passes if p["mated"]]
                strangers = [p for p in passes if not p["mated"]]
                latencies = [p["first_alert"] for p in strangers if p["alerted"]]
                configs[f"{'gate' if gate else 'no_gate'}_N{n_req}"] = {
                    "false_alerts_per_1000_known_passes": 1000.0
                    * sum(p["alerted"] for p in known)
                    / max(len(known), 1),
                    "stranger_alert_rate": sum(p["alerted"] for p in strangers)
                    / max(len(strangers), 1),
                    "median_frames_to_alert": float(np.median(latencies)) if latencies else None,
                    "n_known_passes": len(known),
                    "n_stranger_passes": len(strangers),
                }
        out[model] = {"n_frames": n_frames, "persistence": persistence, "configs": configs}
    return out


# ------------------------------------------------------------------------ runner


def run_all(cache_dir: str | Path, out_dir: str | Path, models: list[str], seed: int = 0) -> dict:
    """Run every experiment the cache supports (E2 needs ``sweep.npz``)."""
    """Run E1-E6 and E8; write ``results/metrics.json`` and the quality models."""
    cache_dir, out_dir = Path(cache_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gallery_cache = load_cache(cache_dir / "gallery.npz")
    probes = load_cache(cache_dir / "probes.npz")
    sweep_path = cache_dir / "sweep.npz"  # absent for TinyFace (no synthetic sweep)
    ps = _probe_set(probes)
    galleries = {m: build_gallery(gallery_cache, m) for m in models}

    results: dict = {
        "gallery_identities": {m: len(g) for m, g in galleries.items()},
        "gallery_detection_rate": float(gallery_cache["detected"].mean()),
        "probe_detection_rate": float(ps.detected.mean()),
    }
    results["E1_clean"] = e1_clean_baseline(probes, ps, galleries)
    if sweep_path.exists():
        results["E2_degradations"] = e2_degradations(load_cache(sweep_path), probes, ps, galleries)
    e3, e4, e8 = e3_e4_quality(probes, ps, galleries, seed, out_dir)
    results["E3_quality_validity"] = e3
    results["E4_gated"] = e4
    results["E6_tracking"] = e6_tracking(probes, ps, galleries, e4, seed)
    results["E8_cue_importance"] = e8
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=1))
    return results
