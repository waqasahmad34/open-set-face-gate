"""Generate every number, table and figure used in the paper and the report.

Nothing in ``paper/`` or ``docs/report.md`` is typed by hand from the
results: this module reads ``results/metrics.json``,
``results/tinyface/metrics.json``, ``results/protocol_summary.json`` and
``results/speed.json`` and writes

    paper/generated/numbers.tex    LaTeX macros (\\NGfa, \\LGfa, ...)
    paper/generated/tab_main.tex   Table: gated vs ungated
    paper/generated/tab_track.tex  Table: alert policies
    paper/generated/fig_*.pdf      figures
    results/numbers.json           the same values, for the Markdown report
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from facegate.eval.plots import METHOD_LABELS, METHOD_STYLE  # noqa: E402

REJECT = "reject_0.2"


def _pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}"


def _int(x: int) -> str:
    return f"{x:,}".replace(",", "{,}")


def collect(results: Path) -> dict[str, str]:
    """All macro values as already-formatted strings."""
    m = json.loads((results / "metrics.json").read_text())
    t = json.loads((results / "tinyface" / "metrics.json").read_text())
    p = json.loads((results / "protocol_summary.json").read_text())
    s = json.loads((results / "speed.json").read_text())
    e4, t4 = m["E4_gated"], t["E4_gated"]
    e6, t6 = m["E6_tracking"], t["E6_tracking"]

    def fa1k(track: dict, model: str, key: str) -> float:
        return track[model]["configs"][key]["false_alerts_per_1000_known_passes"]

    def red(before: float, after: float) -> str:
        return f"{100 * (before - after) / before:.0f}"

    v = {
        # data
        "LFWids": _int(p["lfw_identities"]),
        "LFWimgs": _int(p["lfw_images"]),
        "GalIds": _int(p["gallery_identities"]),
        "GalImgs": _int(p["gallery_images"]),
        "ValMated": _int(p["val_mated_probes"]),
        "ValNonmated": _int(p["val_nonmated_probes"]),
        "TestMated": _int(p["test_mated_probes"]),
        "TestNonmated": _int(p["test_nonmated_probes"]),
        "ProbeDet": _pct(m["probe_detection_rate"]),
        "TFdet": _pct(t["probe_detection_rate"]),
        "TFgalIds": _int(t["gallery_identities"]["r50"]),
        # E1 clean LFW
        "EoneRank": _pct(m["E1_clean"]["r50"]["rank1_accuracy"]),
        "EoneDIR": _pct(m["E1_clean"]["r50"]["test_dir@0.01"]),
        "EoneDIRmbf": _pct(m["E1_clean"]["mbf"]["test_dir@0.01"]),
        "EoneAUROC": f"{m['E1_clean']['r50']['auroc']:.4f}",
        "TFrank": _pct(t["E1_clean"]["r50"]["rank1_accuracy"]),
        "TFauroc": f"{t['E1_clean']['r50']['auroc']:.3f}",
        # E2 (ResNet-50, severity 3)
        "DegMotion": _pct(m["E2_degradations"]["r50"]["rows"]["motion_blur_3"]["fnir"], 0),
        "DegOcc": _pct(m["E2_degradations"]["r50"]["rows"]["occlusion_3"]["fnir"], 0),
        "DegJpeg": _pct(m["E2_degradations"]["r50"]["rows"]["jpeg_3"]["fnir"], 0),
        "DegLowRes": _pct(m["E2_degradations"]["r50"]["rows"]["low_resolution_3"]["fnir"], 0),
        # E3 rank correlation with the genuine score (ResNet-50, LFW)
        **{
            f"Rho{k.capitalize()}": f"{d['spearman_vs_genuine']:.2f}".replace("-0.00", "0.00")
            for k, d in m["E3_quality_validity"]["r50"]["methods"].items()
        },
        # E4 LFW ResNet-50
        "NGfa": _pct(e4["r50"]["no_gate"]["false_alert_rate"]),
        "NGfpir": _pct(e4["r50"]["no_gate"]["fpir"], 2),
        "RNDfa": _pct(e4["r50"]["random"][REJECT]["false_alert_rate"]),
        "LGfa": _pct(e4["r50"]["learned"][REJECT]["false_alert_rate"]),
        "LGfpir": _pct(e4["r50"]["learned"][REJECT]["fpir"], 2),
        "LGcov": _pct(e4["r50"]["learned"][REJECT]["coverage"]),
        "LGred": red(
            e4["r50"]["no_gate"]["false_alert_rate"],
            e4["r50"]["learned"][REJECT]["false_alert_rate"],
        ),
        "NORMfa": _pct(e4["r50"]["norm"][REJECT]["false_alert_rate"]),
        # E4 LFW MobileFaceNet
        "NGfaMbf": _pct(e4["mbf"]["no_gate"]["false_alert_rate"]),
        "LGfaMbf": _pct(e4["mbf"]["learned"][REJECT]["false_alert_rate"]),
        "LGredMbf": red(
            e4["mbf"]["no_gate"]["false_alert_rate"],
            e4["mbf"]["learned"][REJECT]["false_alert_rate"],
        ),
        # E4 TinyFace ResNet-50
        "TFNGfa": _pct(t4["r50"]["no_gate"]["false_alert_rate"]),
        "TFLGfa": _pct(t4["r50"]["learned"][REJECT]["false_alert_rate"]),
        "TFNORMfa": _pct(t4["r50"]["norm"][REJECT]["false_alert_rate"]),
        "TFLGcov": _pct(t4["r50"]["learned"][REJECT]["coverage"]),
        "TFLGred": red(
            t4["r50"]["no_gate"]["false_alert_rate"],
            t4["r50"]["learned"][REJECT]["false_alert_rate"],
        ),
        # E6 tracking
        "TrkNGone": f"{fa1k(e6, 'r50', 'no_gate_N1'):.0f}",
        "TrkNGfive": f"{fa1k(e6, 'r50', 'no_gate_N5'):.0f}",
        "TrkGone": f"{fa1k(e6, 'r50', 'gate_N1'):.0f}",
        "TrkGfive": f"{fa1k(e6, 'r50', 'gate_N5'):.0f}",
        "TrkGfiveStr": _pct(e6["r50"]["configs"]["gate_N5"]["stranger_alert_rate"]),
        "TrkRed": red(fa1k(e6, "r50", "no_gate_N1"), fa1k(e6, "r50", "gate_N5")),
        "TFTrkNGone": f"{fa1k(t6, 'r50', 'no_gate_N1'):.0f}",
        "TFTrkGfive": f"{fa1k(t6, 'r50', 'gate_N5'):.0f}",
        "TrkFrames": str(e6["r50"]["n_frames"]),
        "TrkPersist": f"{e6['r50']['persistence']:.1f}",
        # E7 speed
        "MsDet": f"{s['detect_scrfd10g_320_ms']:.0f}",
        "MsDetSixForty": f"{s['detect_scrfd10g_640_ms']:.0f}",
        "MsRfifty": f"{s['embed_r50_ms']:.0f}",
        "MsMbf": f"{s['embed_mbf_ms']:.0f}",
        "MsQual": f"{s['quality_cues_ms']:.2f}",
        "FpsRfifty": f"{s['fps_one_face_r50']:.1f}",
        "FpsMbf": f"{s['fps_one_face_mbf']:.1f}",
        # E8: top two cues of the learned model (ResNet-50)
        **{
            f"CueTop{'AB'[i]}": name.replace("_", " ")
            for i, name in enumerate(
                sorted(
                    m["E8_cue_importance"]["r50"],
                    key=m["E8_cue_importance"]["r50"].get,
                    reverse=True,
                )[:2]
            )
        },
    }
    demo = results / "demo" / "summary.json"
    if demo.exists():
        import yaml

        d = json.loads(demo.read_text())
        truth = {
            str(k) for k in yaml.safe_load(Path("configs/demo.yaml").read_text())["test_truth"]
        }

        def others(mode: str, key: str) -> int:
            return sum(t.get(key, 0) for k, t in d[mode]["tracks"].items() if k not in truth)

        v["DemoOtherUnkNoGate"] = str(others("without_gate", "unknown"))
        v["DemoOtherUnkGate"] = str(others("with_gate", "unknown"))
        v["DemoExtraAlertsNoGate"] = str(
            sum(1 for a in d["without_gate"]["alerts"] if str(a["track"]) not in truth)
        )
        v["DemoAlertsGate"] = str(len(d["with_gate"]["alerts"]))
    return v


def tab_main(results: Path) -> str:
    """Gated vs ungated, ResNet-50 (full) with MobileFaceNet false alerts."""
    m = json.loads((results / "metrics.json").read_text())["E4_gated"]
    t = json.loads((results / "tinyface" / "metrics.json").read_text())["E4_gated"]
    rows = []
    for key, label in [
        ("no_gate", "No gate"),
        *[(k, METHOD_LABELS[k]) for k in ("random", "norm", "heuristic", "learned")],
    ]:

        def get(d, model, key=key):
            return d[model]["no_gate"] if key == "no_gate" else d[model][key][REJECT]

        a, b, c, d_ = get(m, "r50"), get(m, "mbf"), get(t, "r50"), get(t, "mbf")
        cells = [
            label.replace(" (ours)", " (ours)"),
            _pct(a["coverage"]),
            _pct(a["fpir"], 2),
            _pct(a["false_alert_rate"]),
            _pct(b["false_alert_rate"]),
            _pct(c["coverage"]),
            _pct(c["fpir"], 2),
            _pct(c["false_alert_rate"]),
            _pct(d_["false_alert_rate"]),
        ]
        line = " & ".join(cells) + r" \\"
        rows.append(
            r"\textbf{" + line.split(" & ", 1)[0] + "} & " + line.split(" & ", 1)[1]
            if key == "learned"
            else line
        )
    return (
        "\n".join(
            [
                r"\begin{table*}[t]",
                r"\centering",
                r"\caption{Open-set recognition on mixed-quality test probes. The gate rejects 20\% of "
                r"validation faces; $\tau$ is re-calibrated on the faces that pass for FPIR = 1\%. "
                r"Cov.: share of test faces judged. FA: false alert rate (known person called unknown). "
                r"All values in \%.}",
                r"\label{tab:main}",
                r"\begin{tabular}{l rrrr rrrr}",
                r"\toprule",
                r" & \multicolumn{4}{c}{LFW (synthetic degradations)} & "
                r"\multicolumn{4}{c}{TinyFace (native low resolution)} \\",
                r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
                r"Gate & Cov. & FPIR & FA & FA$_\text{MBF}$ & Cov. & FPIR & FA & FA$_\text{MBF}$ \\",
                r"\midrule",
                *rows,
                r"\bottomrule",
                r"\end{tabular}",
                r"\end{table*}",
            ]
        )
        + "\n"
    )


def tab_track(results: Path) -> str:
    m = json.loads((results / "metrics.json").read_text())["E6_tracking"]
    t = json.loads((results / "tinyface" / "metrics.json").read_text())["E6_tracking"]
    rows = []
    for key, label in [
        ("no_gate_N1", "No gate, $N{=}1$"),
        ("no_gate_N5", "No gate, $N{=}5$"),
        ("gate_N1", "Gate, $N{=}1$"),
        ("gate_N5", "Gate, $N{=}5$"),
    ]:
        a, b, c = m["r50"]["configs"][key], m["mbf"]["configs"][key], t["r50"]["configs"][key]
        rows.append(
            " & ".join(
                [
                    label,
                    f"{a['false_alerts_per_1000_known_passes']:.0f}",
                    _pct(a["stranger_alert_rate"]),
                    f"{b['false_alerts_per_1000_known_passes']:.0f}",
                    f"{c['false_alerts_per_1000_known_passes']:.0f}",
                    _pct(c["stranger_alert_rate"]),
                ]
            )
            + r" \\"
        )
    return (
        "\n".join(
            [
                r"\begin{table}[t]",
                r"\centering",
                r"\caption{Simulated camera passes (30 frames each). FA/1k: false alerts per 1000 passes "
                r"of known people. Str.: share of strangers alerted (\%).}",
                r"\label{tab:track}",
                r"\setlength{\tabcolsep}{4pt}",
                r"\begin{tabular}{l rr r rr}",
                r"\toprule",
                r" & \multicolumn{2}{c}{LFW R50} & LFW MBF & \multicolumn{2}{c}{TinyFace R50} \\",
                r"\cmidrule(lr){2-3}\cmidrule(lr){4-4}\cmidrule(lr){5-6}",
                r"Policy & FA/1k & Str. & FA/1k & FA/1k & Str. \\",
                r"\midrule",
                *rows,
                r"\bottomrule",
                r"\end{tabular}",
                r"\end{table}",
            ]
        )
        + "\n"
    )


def fig_edc(results: Path, out: Path) -> Path:
    """False-alert rate vs discarded share, LFW and TinyFace (ResNet-50)."""
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.75))
    for ax, (name, path) in zip(
        axes,
        [("LFW", results / "metrics.json"), ("TinyFace", results / "tinyface" / "metrics.json")],
        strict=True,
    ):
        data = json.loads(path.read_text())["E3_quality_validity"]["r50"]["methods"]
        for method, d in data.items():
            color, ls = METHOD_STYLE[method]
            ax.plot(
                100 * np.array(d["fraction"]),
                100 * np.array(d["false_alert_rate"]),
                color=color,
                ls=ls,
                lw=1.1,
                label=METHOD_LABELS[method].replace(" (ours)", ""),
            )
        ax.set_title(name, fontsize=7, pad=2)
        ax.set_xlabel("Discarded (%)", fontsize=6.5, labelpad=1)
        ax.tick_params(labelsize=6, pad=1)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("False alert rate (%)", fontsize=6.5, labelpad=1)
    axes[0].legend(fontsize=5, loc="lower left", handlelength=1.8, borderpad=0.3)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    path = out / "fig_edc.pdf"
    fig.savefig(path, metadata={"CreationDate": None})  # reproducible bytes
    plt.close(fig)
    return path


def fig_degradations(results: Path, out: Path) -> Path:
    rows = json.loads((results / "metrics.json").read_text())["E2_degradations"]["r50"]["rows"]
    kinds = ["gaussian_blur", "motion_blur", "low_resolution", "jpeg", "low_light", "occlusion"]
    fig, ax = plt.subplots(figsize=(3.5, 1.6))
    for kind in kinds:
        ys = [100 * rows["clean"]["fnir"]] + [100 * rows[f"{kind}_{s}"]["fnir"] for s in (1, 2, 3)]
        ax.plot([0, 1, 2, 3], ys, marker="o", ms=2.5, lw=1.0, label=kind.replace("_", " "))
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xlabel("Severity (0 = clean)", fontsize=6.5, labelpad=1)
    ax.set_ylabel("FNIR (%)", fontsize=6.5, labelpad=1)
    ax.tick_params(labelsize=6, pad=1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=5, ncol=2, loc="upper left", handlelength=1.5)
    fig.tight_layout(pad=0.3)
    path = out / "fig_degradations.pdf"
    fig.savefig(path, metadata={"CreationDate": None})  # reproducible bytes
    plt.close(fig)
    return path


def make(results: str | Path = "results", paper_dir: str | Path = "paper") -> list[Path]:
    results, out = Path(results), Path(paper_dir) / "generated"
    out.mkdir(parents=True, exist_ok=True)
    values = collect(results)
    (results / "numbers.json").write_text(json.dumps(values, indent=1))
    macros = ["% Generated by `facegate paper-assets` from results/*.json. Do not edit."]
    macros += [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in values.items()]
    paths = [out / "numbers.tex", out / "tab_main.tex", out / "tab_track.tex"]
    paths[0].write_text("\n".join(macros) + "\n")
    paths[1].write_text(tab_main(results))
    paths[2].write_text(tab_track(results))
    return [*paths, fig_edc(results, out), fig_degradations(results, out)]


# ----------------------------------------------------------------- report (Markdown)

MODEL_NAMES = {"r50": "R50", "mbf": "MBF"}


def _md(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def report_tables(results: Path) -> dict[str, str]:
    """Markdown tables for docs/report.md, keyed by placeholder name."""
    m = json.loads((results / "metrics.json").read_text())
    t = json.loads((results / "tinyface" / "metrics.json").read_text())
    p = json.loads((results / "protocol_summary.json").read_text())
    s = json.loads((results / "speed.json").read_text())
    tables: dict[str, str] = {}

    tables["data"] = _md(
        ["", "LFW", "TinyFace"],
        [
            [
                "Enrolled identities",
                _int(p["gallery_identities"]).replace("{,}", ","),
                f"{t['gallery_identities']['r50']:,}",
            ],
            ["Gallery images", f"{p['gallery_images']:,}", "Gallery_Match of enrolled IDs"],
            [
                "Validation probes (mated / non-mated)",
                f"{p['val_mated_probes']:,} / {p['val_nonmated_probes']:,}",
                "split by identity",
            ],
            [
                "Test probes (mated / non-mated)",
                f"{p['test_mated_probes']:,} / {p['test_nonmated_probes']:,}",
                "split by identity",
            ],
            ["Versions per probe", "clean + 4 random degradations", "native (no synthetic damage)"],
            [
                "Faces detected",
                f"{_pct(m['probe_detection_rate'])}%",
                f"{_pct(t['probe_detection_rate'])}% (after 4x upscaling)",
            ],
        ],
    )

    rows = []
    for model in ("r50", "mbf"):
        r = m["E1_clean"][model]
        rows.append(
            [
                MODEL_NAMES[model],
                _pct(r["rank1_accuracy"]) + "%",
                f"{r['auroc']:.4f}",
                _pct(r["test_dir@0.01"]) + "%",
                _pct(r["test_fpir@0.01"], 2) + "%",
            ]
        )
    for model in ("r50", "mbf"):
        r = t["E1_clean"][model]
        rows.append(
            [
                f"{MODEL_NAMES[model]}, TinyFace",
                _pct(r["rank1_accuracy"]) + "%",
                f"{r['auroc']:.3f}",
                _pct(r["test_dir@0.01"]) + "%",
                _pct(r["test_fpir@0.01"], 2) + "%",
            ]
        )
    tables["clean"] = _md(
        ["Backbone", "Rank-1", "AUROC", "DIR at val-calibrated FPIR 1%", "Test FPIR"], rows
    )

    kinds = ["gaussian_blur", "motion_blur", "low_resolution", "jpeg", "low_light", "occlusion"]
    rows = []
    for model in ("r50", "mbf"):
        rr = m["E2_degradations"][model]["rows"]
        for kind in kinds:
            cells = [MODEL_NAMES[model], kind.replace("_", " ")]
            for sev in (1, 2, 3):
                x = rr[f"{kind}_{sev}"]
                cells.append(f"{_pct(x['fnir'])}% ({_pct(x['detection_rate'], 0)}%)")
            rows.append(cells)
    tables["degradations"] = _md(
        ["Backbone", "Degradation", "Severity 1", "Severity 2", "Severity 3"], rows
    )

    rows = []
    for name, data in (("LFW", m), ("TinyFace", t)):
        for model in ("r50", "mbf"):
            meth = data["E3_quality_validity"][model]["methods"]
            rows.append(
                [name, MODEL_NAMES[model]]
                + [
                    f"{meth[k]['spearman_vs_genuine']:.2f}".replace("-0.00", "0.00")
                    for k in ("random", "norm", "heuristic", "learned")
                ]
            )
    tables["spearman"] = _md(
        ["Dataset", "Backbone", "Random", "Feature norm", "Heuristic", "Learned"], rows
    )

    for name, data in (("lfw", m), ("tinyface", t)):
        rows = []
        for model in ("r50", "mbf"):
            d = data["E4_gated"][model]
            entries = [("No gate", d["no_gate"])] + [
                (METHOD_LABELS[k], d[k][REJECT]) for k in ("random", "norm", "heuristic", "learned")
            ]
            for label, r in entries:
                rows.append(
                    [
                        MODEL_NAMES[model],
                        label,
                        _pct(r["coverage"]) + "%",
                        _pct(r["fpir"], 2) + "%",
                        _pct(r["fnir"]) + "%",
                        _pct(r["false_alert_rate"]) + "%",
                        _pct(r["misid_rate"], 2) + "%",
                    ]
                )
        tables[f"gated_{name}"] = _md(
            ["Backbone", "Gate", "Coverage", "FPIR", "FNIR", "False alerts", "Misidentified"], rows
        )

    rows = []
    for name, data in (("LFW", m), ("TinyFace", t)):
        for model in ("r50", "mbf"):
            d = data["E4_gated"][model]["learned"]
            for rej in ("reject_0.1", "reject_0.2", "reject_0.3"):
                r = d[rej]
                rows.append(
                    [
                        name,
                        MODEL_NAMES[model],
                        rej.split("_")[1],
                        _pct(r["coverage"]) + "%",
                        _pct(r["fpir"], 2) + "%",
                        _pct(r["false_alert_rate"]) + "%",
                    ]
                )
    tables["reject_sweep"] = _md(
        ["Dataset", "Backbone", "Val. reject rate", "Test coverage", "FPIR", "False alerts"], rows
    )

    rows = []
    for name, data in (("LFW", m), ("TinyFace", t)):
        for model in ("r50", "mbf"):
            cfg = data["E6_tracking"][model]["configs"]
            for key in ("no_gate_N1", "no_gate_N3", "no_gate_N5", "gate_N1", "gate_N3", "gate_N5"):
                r = cfg[key]
                gate, n = key.rsplit("_N", 1)
                lat = r["median_frames_to_alert"]
                rows.append(
                    [
                        name,
                        MODEL_NAMES[model],
                        "yes" if gate == "gate" else "no",
                        n,
                        f"{r['false_alerts_per_1000_known_passes']:.0f}",
                        _pct(r["stranger_alert_rate"]) + "%",
                        "-" if lat is None else f"{lat + 1:.0f}",
                    ]
                )
    tables["tracking"] = _md(
        [
            "Dataset",
            "Backbone",
            "Gate",
            "N",
            "False alerts / 1000 known passes",
            "Strangers alerted",
            "Median alert frame",
        ],
        rows,
    )

    rows = []
    for name, data in (("LFW", m), ("TinyFace", t)):
        for model in ("r50", "mbf"):
            imp = data["E8_cue_importance"][model]
            top = sorted(imp, key=imp.get, reverse=True)
            rows.append(
                [name, MODEL_NAMES[model]]
                + [f"{k.replace('_', ' ')} ({imp[k]:.2f})" for k in top[:3]]
            )
    tables["cues"] = _md(["Dataset", "Backbone", "1st cue", "2nd cue", "3rd cue"], rows)

    demo_path = results / "demo" / "summary.json"
    if demo_path.exists():
        tables["demo"] = demo_table(demo_path, Path("configs/demo.yaml"))

    tables["speed"] = _md(
        ["Stage", "Time per face (ms)"],
        [
            ["Detection, SCRFD-10G, 320x320 input", f"{s['detect_scrfd10g_320_ms']:.1f}"],
            ["Detection, SCRFD-10G, 640x640 input", f"{s['detect_scrfd10g_640_ms']:.1f}"],
            ["Alignment", f"{s['align_ms']:.2f}"],
            ["Quality cues", f"{s['quality_cues_ms']:.2f}"],
            ["Embedding, ArcFace ResNet-50", f"{s['embed_r50_ms']:.1f}"],
            ["Embedding, ArcFace MobileFaceNet", f"{s['embed_mbf_ms']:.1f}"],
            [
                "Total, ResNet-50 (frames per second)",
                f"{s['total_one_face_r50_ms']:.0f} ({s['fps_one_face_r50']:.1f} fps)",
            ],
            [
                "Total, MobileFaceNet (frames per second)",
                f"{s['total_one_face_mbf_ms']:.0f} ({s['fps_one_face_mbf']:.1f} fps)",
            ],
        ],
    )
    return tables


def render_report(results: str | Path = "results", docs: str | Path = "docs") -> Path:
    """Fill docs/report_template.md with numbers ({{Name}}) and tables ({{TABLE:name}})."""
    results, docs = Path(results), Path(docs)
    values = {k: v.replace("{,}", ",") for k, v in collect(results).items()}
    text = (docs / "report_template.md").read_text()
    for name, table in report_tables(results).items():
        text = text.replace("{{TABLE:" + name + "}}", table)
    for name, value in values.items():
        text = text.replace("{{" + name + "}}", value)
    if "{{" in text:
        missing = sorted(
            {
                text[i : text.index("}}", i) + 2]
                for i in range(len(text))
                if text.startswith("{{", i)
            }
        )
        raise KeyError(f"unfilled placeholders in report: {missing}")
    out = docs / "report.md"
    out.write_text(
        "<!-- Generated by `facegate paper-assets` from docs/report_template.md "
        "and results/*.json. Edit the template, not this file. -->\n\n" + text
    )
    return out


README_RESULTS = """Key results (thresholds fitted on validation people, measured on separate test
people; R50 = ArcFace ResNet-50, MBF = ArcFace MobileFaceNet):

| Setting | No gate | Learned quality gate |
|---|---|---|
| LFW + synthetic degradations, R50: false alerts (known person called unknown) | {NGfa}% | **{LGfa}%** ({LGcov}% of faces judged) |
| LFW + synthetic degradations, MBF: false alerts | {NGfaMbf}% | **{LGfaMbf}%** |
| TinyFace (native low resolution), R50: false alerts | {TFNGfa}% | **{TFLGfa}%** |
| LFW, simulated 30-frame camera passes, R50: false alerts per 1000 known-person passes | {TrkNGone} (alert on 1st unknown frame) | **{TrkGfive}** (gate + 5 good unknown frames), {TrkGfiveStr}% of strangers still alerted |

All gates run at the same validation-calibrated false-accept rate (FPIR = 1%).
A random gate that skips the same share of faces gives no improvement. On CPU
(2 cores), one face takes about {MsDet} ms to detect and {MsRfifty} ms (R50) or
{MsMbf} ms (MBF) to embed.

Full tables: [`results/tables.md`](results/tables.md),
[`results/tinyface/tables.md`](results/tinyface/tables.md) and the
[report](docs/report.md).

![Error versus discard](results/figures/edc_r50.png)
![Tracked alerts](results/figures/tracking.png)
"""


def render_readme(results: str | Path = "results", readme: str | Path = "README.md") -> Path:
    """Replace the block between the RESULTS markers in README.md."""
    readme = Path(readme)
    values = {k: v.replace("{,}", ",") for k, v in collect(Path(results)).items()}
    start, end = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    text = readme.read_text()
    if start not in text:
        return readme
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    block = "\n<!-- generated by `facegate paper-assets` -->\n" + README_RESULTS.format(**values)
    readme.write_text(head + start + block + end + tail)
    return readme


def demo_table(summary_path: Path, demo_cfg: Path) -> str:
    """Per-person verdicts and alerts in the video demo, with and without the gate.

    Each cell counts the frames of that person's main track that were judged
    correctly / wrongly / skipped as low quality. For an enrolled person a wrong
    verdict is UNKNOWN or another name; for a visitor it is any enrolled name.
    """
    import yaml

    summary = json.loads(summary_path.read_text())
    truth = {str(k): v for k, v in yaml.safe_load(demo_cfg.read_text())["test_truth"].items()}

    def cell(verdicts: dict, person: str) -> str:
        enrolled = person.startswith("Staff")
        total = sum(n for k, n in verdicts.items() if k != "low_quality")
        right = verdicts.get(person if enrolled else "unknown", 0)
        return f"{right} / {total - right} / {verdicts.get('low_quality', 0)}"

    rows = []
    for tid, person in truth.items():
        cells = [person, "enrolled" if person.startswith("Staff") else "not enrolled"]
        for mode in ("with_gate", "without_gate"):
            r = summary[mode]
            times = [a["time_s"] for a in r["alerts"] if str(a["track"]) == tid]
            cells += [
                cell(r["tracks"].get(tid, {}), person),
                f"yes, at {times[0]} s" if times else "no",
            ]
        rows.append(cells)
    extra = ["Other (short or split tracks)", "-"]
    for mode in ("with_gate", "without_gate"):
        r = summary[mode]
        others = [v for k, v in r["tracks"].items() if k not in truth]
        unknown = sum(v.get("unknown", 0) for v in others)
        alerts = sum(1 for a in r["alerts"] if str(a["track"]) not in truth)
        extra += [f"{unknown} unknown verdicts", f"{alerts} extra alert(s)"]
    rows.append(extra)
    header = [
        "Person",
        "Role",
        "Gate on: right / wrong / skipped",
        "Alert",
        "Gate off: right / wrong / skipped",
        "Alert",
    ]
    return _md(header, rows)
