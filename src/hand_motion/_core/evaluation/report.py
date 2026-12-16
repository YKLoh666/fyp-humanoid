"""Render evaluation tables and motion diagnostics as a standalone HTML report."""

import base64
import html
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = {
    "orientation_refined": "Learned hand orientation",
    "wrist_refined": "Learned wrist movement",
    "refined": "Orientation and wrist refinement",
    "raw": "Raw WiLoR",
    "linear": "Linear gap filling",
    "savgol": "Savitzky–Golay smoothing",
    "one_euro": "1-Euro smoothing",
    "shape": "Fixed hand shape",
    "articulation": "Fixed shape + rotation smoothing",
    "structured_init": "Structured MANO initializer",
    "const_rot_control": "Structured initializer + constant-rotation control",
}
METHOD_DESCRIPTIONS = {
    "orientation_refined": "Correct whole-hand orientation while preserving stabilized finger geometry.",
    "wrist_refined": "Refine wrist movement while preserving average segment placement.",
    "refined": "Combine learned hand orientation and wrist movement while preserving stabilized articulation.",
    "raw": "One WiLoR estimate per frame.",
    "linear": "Fill short gaps with straight lines between detected joint positions.",
    "savgol": "Smooth joint positions with a short polynomial window.",
    "one_euro": "Adjust joint smoothing according to movement speed.",
    "shape": "Use one hand shape for the recording and retain the detected poses and wrist positions.",
    "articulation": "Fix the hand shape and smooth how the palm and fingers turn.",
    "structured_init": "Fix the hand shape and smooth the rotations and wrist position.",
    "const_rot_control": "Turn the structured initializer by a constant rotation fitted on training recordings.",
}
DIAGNOSTICS = {
    "fingertip_mpjpe": "Fingertip error (mm)",
    "direction_deg": "Bone direction error (°)",
    "bone_error": "Bone-length error (mm)",
    "bone_variation": "Bone-length variation (mm)",
    "gt_bone_variation": "GT bone-length variation (mm)",
    "depth_mm": "Absolute depth error (mm)",
    "depth_bias_mm": "Signed depth bias (mm)",
    "wrist_acceleration": "Wrist acceleration error (mm/s²)",
    "pose_speed_ratio": "Pose speed / GT",
    "wrist_speed_ratio": "Wrist speed / GT",
    "best_lag_frames": "Pose diagnostic lag (frames)",
    "wrist_lag_frames": "Wrist diagnostic lag (frames)",
    "wrist_displacement_10_mm": "10-frame wrist displacement error (mm)",
    "moving_speed_ratio": "Moving wrist speed / GT",
}
CSS = """
:root{color-scheme:light;--ink:#172b3a;--muted:#526573;--line:#dce3e8}
*{box-sizing:border-box}body{margin:0;background:#f6f8fa;color:var(--ink);font:16px/1.6 system-ui,sans-serif}
main{max-width:1160px;margin:auto;padding:40px 28px 72px}h1{font-size:32px;line-height:1.2;margin:0 0 12px}
h2{font-size:23px;margin:0 0 10px}h3{font-size:18px;margin:24px 0 10px}p{margin:10px 0;color:var(--muted)}
section,details{background:white;border:1px solid var(--line);border-radius:10px;padding:24px;margin:24px 0}
nav{display:flex;gap:20px;flex-wrap:wrap;margin:22px 0}a{color:#176a80;text-underline-offset:3px}
figure{margin:20px 0}img{display:block;width:100%;height:auto}figcaption{color:var(--muted);font-size:14px;margin-top:8px}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
th,td{padding:12px 10px;border-bottom:1px solid var(--line);text-align:right;vertical-align:top}
th:first-child,td:first-child{text-align:left}thead th{font-weight:600;color:var(--muted);background:#f5f8fa}
tr.combined{background:#eef7f7}tr.baseline{font-weight:600}summary{cursor:pointer;font-weight:650;font-size:18px}
.detail-body{padding-top:12px}.scope{border-left:3px solid #a25c22;padding-left:14px}
@media(max-width:650px){main{padding:24px 12px}section,details{padding:16px}h1{font-size:26px}th,td{padding:8px}}
@media print{body{background:white}main{padding:0;max-width:none}section{break-inside:avoid}nav{display:none}details{break-inside:avoid}}
"""


def method_labels(checkpoints=None):
    return LABELS.copy()


def format_summary(summary, coverage, checkpoints=None, aggregation_unit="recording"):
    labels = method_labels(checkpoints)
    columns = [
        "mpjpe20",
        "acceleration",
        "aperture_mm",
        "palm_fingertips_mm",
        "wrist_velocity",
        "wrist_mm",
        "depth_mm",
        "wrist_acceleration",
        "direction_deg",
    ]
    detected = summary.loc[summary.subset == "detected"].set_index("method")[columns]
    return (
        f"Detected frames: same timestamps, {aggregation_unit} macro averages\n"
        + detected.rename(index=labels).round(2).to_string()
        + "\n\nUnits: pose/bone/wrist/depth mm; acceleration mm/s²; directions degrees.\n"
        + "Wrist-relative pose and absolute camera-space wrist are evaluated separately.\n"
        + "\nCoverage (before track exclusions)\n"
        + coverage.rename(index=labels).round(2).to_string()
        + "\n"
    )


def render_report(results, subset="detected", reference=None, output=None):
    """Render readable metric groups and paired uncertainty from saved results."""
    from matplotlib.figure import Figure

    results = Path(results)
    output = Path(output) if output is not None else results
    output.mkdir(parents=True, exist_ok=True)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    for filename in ("motion_fidelity.png", "method_comparison.png", "paired_changes.png"):
        (figures / filename).unlink(missing_ok=True)
    metadata = json.loads((results / "evaluation.json").read_text())
    aggregation_unit = metadata.get("aggregation_unit", "recording")
    if aggregation_unit not in ("recording", "subject"):
        raise ValueError("unknown report aggregation unit")
    labels = method_labels(metadata.get("checkpoints"))
    labels.update(
        {
            "refined": "Combined refinement",
            "structured_init": "Structured MANO initializer",
            "const_rot_control": "Constant rotation control",
            "savgol": "Savitzky–Golay",
            "one_euro": "One Euro",
            "orientation_refined": "Orientation correction",
            "wrist_refined": "Wrist correction",
        }
    )
    summary = pd.read_csv(results / "summary.csv")
    subjects = pd.read_csv(results / "subjects.csv")
    coverage_frame = pd.read_csv(results / "coverage_summary.csv")
    method_aliases = {"stabilized": "structured_init", "calibrated": "const_rot_control"}
    for table in (summary, subjects, coverage_frame):
        if "method" in table:
            table["method"] = table["method"].replace(method_aliases)
    coverage = coverage_frame.set_index("method")
    selected = summary.loc[summary.subset == subset].set_index("method").drop(columns="subset")
    if selected.empty or not selected.mpjpe20.notna().any():
        raise ValueError(f"no scored frames in subset {subset!r}")
    order = [
        m
        for m in (
            "raw",
            "linear",
            "savgol",
            "one_euro",
            "structured_init",
            "const_rot_control",
            "orientation_refined",
            "wrist_refined",
            "refined",
        )
        if m in selected.index
    ]
    order.extend(m for m in selected.index if m not in order)
    primary = [m for m in order if m not in ("linear", "orientation_refined", "wrist_refined")]
    selected = selected.loc[order]
    metrics = {
        "mpjpe20": ("Wrist-relative joint error", "mm"),
        "palm_fingertips_mm": ("Palm-frame fingertip error", "mm"),
        "aperture_mm": ("Thumb-to-fingertip distance error", "mm"),
        "wrist_mm": ("Wrist position error", "mm"),
        "wrist_velocity": ("Wrist velocity error", "mm/s"),
        "wrist_acceleration": ("Wrist acceleration error", "mm/s²"),
    }
    metrics = {k: v for k, v in metrics.items() if k in selected and selected[k].notna().any()}
    parts = ["<header><h1>Hand-motion refinement</h1>"]
    subjects_text = ", ".join(sorted(subjects.subject.unique()))
    parts.append(
        f"<p>{html.escape(subjects_text)} · {len(metadata['recordings'])} recordings · "
        f"{html.escape(', '.join(metadata['split']))} split · {html.escape(subset)} frames</p></header>"
    )
    parts.append(
        '<nav aria-label="Report sections"><a href="#comparison">Method comparison</a>'
        '<a href="#paired">Paired changes</a><a href="#movement">Movement preservation</a>'
        '<a href="#details">Details and definitions</a></nav>'
    )
    parts.append(
        f"<p>Each {aggregation_unit} contributes equally. Accuracy comparisons use matching frames. "
        "Error measures are better when lower. Speed ratios are best near 1.</p>"
    )
    if metadata.get("test_exposure"):
        parts.append(
            f'<p class="scope">Evaluation context — {html.escape(metadata["test_exposure"])}. '
            f"{aggregation_unit.capitalize()}-level intervals describe this cohort.</p>"
        )

    def table(data, names=None):
        frame = data.rename(index=labels, columns=names or {})
        rendered = frame.to_html(
            float_format=lambda x: f"{x:,.2f}" if abs(x) >= 0.005 else "0.00", na_rep="—", border=0
        )
        for method, style in (("refined", "combined"), ("structured_init", "baseline")):
            rendered = rendered.replace(
                f"<tr>\n      <th>{html.escape(labels[method])}</th>",
                f'<tr class="{style}">\n      <th>{html.escape(labels[method])}</th>',
            )
        return '<div class="scroll">' + rendered + "</div>"

    def figure(fig, name, alt, caption):
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=160, facecolor="white", bbox_inches="tight")
        (figures / f"{name}.png").write_bytes(buffer.getvalue())
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return (
            f'<figure><img alt="{html.escape(alt)}" src="data:image/png;base64,{encoded}">'
            f"<figcaption>{html.escape(caption)}</figcaption></figure>"
        )

    parts.append(
        '<section id="comparison"><h2>Method comparison</h2>'
        "<p>Each panel has its own scale and unit. Bars start at zero. "
        "Teal identifies the combined method and dark blue the structured initializer.</p>"
    )
    fig = Figure(figsize=(13, 3.6 * ((len(metrics) + 1) // 2)), layout="constrained")
    axes = fig.subplots((len(metrics) + 1) // 2, 2, squeeze=False).ravel()
    colors = {"refined": "#087e8b", "structured_init": "#263f5b"}
    for ax, (metric, (title, unit)) in zip(axes, metrics.items()):
        values = selected.loc[primary, metric]
        ax.barh(
            np.arange(len(primary)),
            values,
            color=[colors.get(m, "#a8b7c4") for m in primary],
            height=0.6,
        )
        ax.set_yticks(np.arange(len(primary)), [labels[m] for m in primary], fontsize=10)
        ax.invert_yaxis()
        maximum = max(values.max(), 0.001)
        ax.set_xlim(0, maximum * 1.28)
        for i, value in enumerate(values):
            if pd.notna(value):
                ax.text(value + maximum * 0.025, i, f"{value:,.2f}", va="center", fontsize=10)
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=12)
        ax.set_xlabel(f"{unit} · lower is better", fontsize=10)
        ax.grid(axis="x", color="#e6ebef")
        ax.set_axisbelow(True)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.tick_params(axis="y", length=0)
    for ax in axes[len(metrics) :]:
        ax.set_visible(False)
    parts.append(
        figure(
            fig,
            "method_comparison",
            "Absolute errors by method with exact values",
            "The component comparisons appear below. Each panel represents a different error measure.",
        )
    )
    parts.append("</section>")

    parts.append('<section id="paired"><h2>Combined refinement versus initializer</h2>')
    paired_path = results / "paired.csv"
    paired = (
        pd.read_csv(paired_path)
        if paired_path.exists() and paired_path.stat().st_size > 1
        else pd.DataFrame()
    )
    if not paired.empty:
        paired["method"] = paired["method"].replace(method_aliases)
        paired["reference"] = paired["reference"].replace(method_aliases)
    if not paired.empty and "refined" in selected.index and "structured_init" in selected.index:
        changes = paired[
            (paired.method == "refined")
            & (paired.reference == "structured_init")
            & (paired.subset == subset)
        ].set_index("metric")
        keys = [k for k in metrics if k in changes.index and selected.loc["structured_init", k] > 0]
        if keys:
            rows = changes.loc[keys].copy()
            numerical_zero = rows[["difference", "lo", "hi"]].abs().max(axis=1) < 1e-5
            rows.loc[numerical_zero, ["difference", "lo", "hi"]] = 0.0
            scale = 100 / selected.loc["structured_init", keys]
            mean = rows.difference * scale
            low, high = rows.lo * scale, rows.hi * scale
            fig = Figure(figsize=(11, max(3.4, len(keys) * 0.65)), layout="constrained")
            ax = fig.subplots()
            for i, key in enumerate(keys):
                color = "#64748b" if mean[key] == 0 else "#176e98" if mean[key] < 0 else "#ad571b"
                if rows.loc[key, "recordings"] >= 2 and np.isfinite([low[key], high[key]]).all():
                    ax.plot([low[key], high[key]], [i, i], color=color, linewidth=2)
                ax.scatter(mean[key], i, color=color, s=45, zorder=3)
            ax.tick_params(axis="y", length=0)
            ax.axvline(0, color="#526573", linewidth=1)
            ax.set_yticks(range(len(keys)), [metrics[k][0] for k in keys], fontsize=11)
            ax.invert_yaxis()
            ax.set_xlabel(
                "Error change relative to initializer mean (%)\n← Lower error                         Higher error →"
            )
            ax.grid(axis="x", color="#e6ebef")
            for spine in ("top", "right", "left"):
                ax.spines[spine].set_visible(False)
            parts.append(
                figure(
                    fig,
                    "paired_changes",
                    "Paired error differences with 95% bootstrap intervals",
                    f"Dots show paired mean differences. Lines show 95% {aggregation_unit}-bootstrap intervals. Values are divided by the initializer's mean error. An interval crossing zero includes both improvement and deterioration. Changes smaller than 0.00001 in the metric unit are displayed as zero.",
                )
            )
            display = rows[["difference", "lo", "hi"]].copy()
            display.index = [f"{metrics[k][0]} ({metrics[k][1]})" for k in keys]
            parts.append(
                table(display, {"difference": "Mean change", "lo": "95% lower", "hi": "95% upper"})
            )
    else:
        parts.append(
            "<p>Paired uncertainty is unavailable for this comparison. See paired.csv for available references.</p>"
        )
    parts.append("</section>")

    parts.append(
        '<section id="movement"><h2>Movement preservation</h2>'
        "<p>Check these alongside acceleration error. A speed ratio below 1 indicates less movement than GT. "
        "Positive lag means the prediction trails GT. Wrist motion is measured in camera coordinates.</p>"
    )
    movement = {
        "wrist_displacement_10_mm": "10-frame displacement error (mm)",
        "wrist_speed_ratio": "Speed / GT · target 1",
        "moving_speed_ratio": "Moving speed / GT · target 1",
        "wrist_lag_frames": "Lag (frames) · target 0",
    }
    movement = {k: v for k, v in movement.items() if k in selected}
    parts.append(table(selected.loc[primary, list(movement)], movement) + "</section>")
    parts.append('<div id="details"><h2>Details and definitions</h2>')
    details = [
        (
            "Component comparisons",
            table(
                selected.reindex(columns=list(metrics)),
                {k: f"{v[0]} ({v[1]})" for k, v in metrics.items()},
            ),
        ),
        (
            "Method definitions",
            table(pd.Series(METHOD_DESCRIPTIONS, name="Processing").reindex(order).to_frame()),
        ),
        (
            "Output coverage",
            "<p>Coverage includes eligible GT frames before accuracy-track exclusions.</p>"
            + table(coverage),
        ),
        (
            "Additional diagnostics",
            table(selected.reindex(columns=DIAGNOSTICS).dropna(axis=1, how="all"), DIAGNOSTICS),
        ),
    ]
    for title, content in details:
        parts.append(
            f'<details><summary>{title}</summary><div class="detail-body">{content}</div></details>'
        )
    if subjects.subject.nunique() > 1:
        by_subject = (
            subjects[subjects.subset == subset]
            .pivot(index="method", columns="subject", values="mpjpe20")
            .reindex(order)
        )
        parts.append(
            "<details><summary>Joint error by subject (mm)</summary>"
            + table(by_subject)
            + "</details>"
        )
    gaps = summary[summary.subset == "gaps"].set_index("method")
    if not gaps.empty:
        parts.append(
            "<details><summary>Short-gap interpolation</summary>"
            + table(
                gaps.reindex(columns=list(metrics)),
                {k: f"{v[0]} ({v[1]})" for k, v in metrics.items()},
            )
            + "</details>"
        )
    if reference is not None:
        reference = Path(reference)
        old_meta = json.loads((reference / "evaluation.json").read_text())
        if (
            set(old_meta["recordings"]) != set(metadata["recordings"])
            or old_meta["split"] != metadata["split"]
        ):
            raise ValueError("policy comparison requires identical recordings and split")
        previous = pd.read_csv(reference / "summary.csv")
        if "method" in previous:
            previous["method"] = previous["method"].replace(
                {"stabilized": "structured_init", "calibrated": "const_rot_control"}
            )
        previous = previous[previous.subset == subset].set_index("method")
        common = selected.index.intersection(previous.index)
        delta = selected.loc[common, list(metrics)] - previous.loc[common, list(metrics)]
        parts.append(
            "<details><summary>Change from supplied reference evaluation</summary>"
            + table(delta, {k: f"{v[0]} ({v[1]})" for k, v in metrics.items()})
            + "</details>"
        )
    parts.append(
        "</div><footer><p>Joint error uses wrist-relative camera axes. Palm-frame fingertip error removes whole-hand orientation independently for prediction and GT. Aperture is the error in four thumb-to-fingertip distances. These measures assess human motion inputs for retargeting.</p><p>Source files — summary.csv, recordings.csv, paired.csv and evaluation.json. Charts are also saved as PNG files in figures/.</p></footer>"
    )
    path = output / "report.html"
    path.write_text(
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Hand-motion evaluation</title>'
        + f"<style>{CSS}</style></head><body><main>"
        + "".join(parts)
        + "</main></body></html>",
        encoding="utf-8",
    )
    (output / "summary.txt").write_text(
        format_summary(summary, coverage, metadata.get("checkpoints"), aggregation_unit), encoding="utf-8"
    )
    return path
