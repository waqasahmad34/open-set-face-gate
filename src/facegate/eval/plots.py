"""Figures and tables for the report and the paper, built from metrics.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

METHOD_LABELS = {
    "random": "Random (control)",
    "norm": "Feature norm",
    "heuristic": "Heuristic cues",
    "learned": "Learned (ours)",
}
METHOD_STYLE = {
    "random": ("#888888", ":"),
    "norm": ("#2C5F8F", "--"),
    "heuristic": ("#C98A1B", "-."),
    "learned": ("#B4472B", "-"),
}
MODEL_LABELS = {"r50": "ArcFace ResNet-50", "mbf": "ArcFace MobileFaceNet"}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def fig_edc(metrics: dict, out: Path) -> list[Path]:
    """E3: error-versus-discard curves, one figure per backbone."""
    paths = []
    for model, data in metrics["E3_quality_validity"].items():
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
        for method, m in data["methods"].items():
            color, ls = METHOD_STYLE[method]
            frac = 100 * np.array(m["fraction"])
            axes[0].plot(
                frac,
                100 * np.array(m["false_alert_rate"]),
                color=color,
                ls=ls,
                label=METHOD_LABELS[method],
            )
            axes[1].plot(frac, 100 * np.array(m["fpir"]), color=color, ls=ls)
        axes[0].set(
            xlabel="Faces discarded (%)",
            ylabel="False alert rate (%)",
            title="Known people flagged unknown",
        )
        axes[1].set(
            xlabel="Faces discarded (%)", ylabel="FPIR (%)", title="Strangers accepted as known"
        )
        axes[0].legend(fontsize=7)
        fig.suptitle(MODEL_LABELS.get(model, model), fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        path = out / f"edc_{model}.png"
        fig.savefig(path)
        plt.close(fig)
        paths.append(path)
    return paths


def fig_degradations(metrics: dict, out: Path) -> Path:
    """E2: FNIR at the clean-calibrated threshold, per degradation and severity."""
    models = list(metrics["E2_degradations"])
    kinds = sorted(
        {k.rsplit("_", 1)[0] for k in metrics["E2_degradations"][models[0]]["rows"] if k != "clean"}
    )
    fig, axes = plt.subplots(1, len(models), figsize=(3.5 * len(models), 2.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, model in zip(axes, models, strict=True):
        rows = metrics["E2_degradations"][model]["rows"]
        clean = 100 * rows["clean"]["fnir"]
        for kind in kinds:
            ys = [clean] + [100 * rows[f"{kind}_{s}"]["fnir"] for s in (1, 2, 3)]
            ax.plot([0, 1, 2, 3], ys, marker="o", ms=3, label=kind.replace("_", " "))
        ax.set(
            xlabel="Severity (0 = clean)", title=MODEL_LABELS.get(model, model), xticks=[0, 1, 2, 3]
        )
    axes[0].set_ylabel("FNIR at FPIR = 1% (%)")
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    path = out / "degradations.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_tracking(metrics: dict, out: Path) -> Path:
    """E6: false alerts per 1000 known-person passes for each alert policy."""
    models = list(metrics["E6_tracking"])
    fig, axes = plt.subplots(1, len(models), figsize=(3.5 * len(models), 2.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, model in zip(axes, models, strict=True):
        cfg = metrics["E6_tracking"][model]["configs"]
        ns = [1, 3, 5]
        x = np.arange(len(ns))
        for offset, gate, color in ((-0.18, "no_gate", "#888888"), (0.18, "gate", "#B4472B")):
            vals = [cfg[f"{gate}_N{n}"]["false_alerts_per_1000_known_passes"] for n in ns]
            ax.bar(
                x + offset,
                vals,
                width=0.36,
                color=color,
                label="With gate" if gate == "gate" else "No gate",
            )
        ax.set(
            xticks=x,
            xticklabels=[f"N={n}" for n in ns],
            title=MODEL_LABELS.get(model, model),
            xlabel="Unknown frames required",
        )
    axes[0].set_ylabel("False alerts / 1000 passes")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    path = out / "tracking.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def tables_markdown(metrics: dict) -> str:
    """Markdown tables pasted into the report (also saved as tables.md)."""
    lines = [
        "## E1: clean baseline (test identities)",
        "",
        "| Backbone | Rank-1 | AUROC | DIR@FPIR=1% | DIR@FPIR=0.1% |",
        "|---|---|---|---|---|",
    ]
    for model, r in metrics["E1_clean"].items():
        lines.append(
            f"| {MODEL_LABELS.get(model, model)} | {100 * r['rank1_accuracy']:.1f}% | "
            f"{r['auroc']:.4f} | {100 * r['test_dir@0.01']:.1f}% | "
            f"{100 * r['test_dir@0.001']:.1f}% |"
        )
    lines += [
        "",
        "## E4: gated vs ungated, mixed-quality test probes (val reject rate 20%)",
        "",
        "| Backbone | Gate | Coverage | FPIR | FNIR | False alert rate | Misid. rate |",
        "|---|---|---|---|---|---|---|",
    ]
    for model, data in metrics["E4_gated"].items():
        rows = [("No gate", data["no_gate"])]
        rows += [
            (METHOD_LABELS[m], data[m]["reject_0.2"])
            for m in ("random", "norm", "heuristic", "learned")
        ]
        for name, r in rows:
            label = MODEL_LABELS.get(model, model)
            lines.append(
                f"| {label} | {name} | {100 * r['coverage']:.1f}% | "
                f"{100 * r['fpir']:.2f}% | {100 * r['fnir']:.1f}% | "
                f"{100 * r['false_alert_rate']:.1f}% | {100 * r['misid_rate']:.2f}% |"
            )
    lines += [
        "",
        "## E6: simulated camera passes (30 frames each)",
        "",
        "| Backbone | Policy | False alerts / 1000 known passes | Strangers alerted | "
        "Median frames to alert |",
        "|---|---|---|---|---|",
    ]
    for model, data in metrics["E6_tracking"].items():
        for key, r in data["configs"].items():
            lat = r["median_frames_to_alert"]
            lines.append(
                f"| {MODEL_LABELS.get(model, model)} | {key} | "
                f"{r['false_alerts_per_1000_known_passes']:.1f} | "
                f"{100 * r['stranger_alert_rate']:.1f}% | "
                f"{'-' if lat is None else f'{lat:.0f}'} |"
            )
    return "\n".join(lines) + "\n"


def make_all(metrics_path: str | Path, out_dir: str | Path) -> list[Path]:
    _style()
    metrics = json.loads(Path(metrics_path).read_text())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = fig_edc(metrics, out) + [fig_tracking(metrics, out)]
    if "E2_degradations" in metrics:
        paths.append(fig_degradations(metrics, out))
    table_path = out.parent / "tables.md"
    table_path.write_text(tables_markdown(metrics))
    return [*paths, table_path]
