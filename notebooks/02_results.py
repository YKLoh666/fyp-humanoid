# %% [markdown]
# # Hand refinement: results explorer
# Change the results folder below and run all cells. Tables use recording-macro
# averages. Raw WiLoR is compared on detected frames only; common-support and
# native-support results remain separate. This notebook also writes an offline HTML report.

# %%
import base64
import html
import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, display

ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "pyproject.toml").exists())
RESULTS_DIR = ROOT / "work/results/eval"  # change to another evaluation output
SUBSET = "common"  # "common", "detected", or "native"
REFERENCE = "linear"

summary = pd.read_csv(RESULTS_DIR / "summary.csv")
tracks = pd.read_csv(RESULTS_DIR / "tracks.csv")
recordings = pd.read_csv(RESULTS_DIR / "recordings.csv")
subjects = pd.read_csv(RESULTS_DIR / "subjects.csv")
coverage = pd.read_csv(RESULTS_DIR / "coverage_summary.csv")
paired = pd.read_csv(RESULTS_DIR / "paired.csv")
metadata_path = RESULTS_DIR / "evaluation.json"
metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
FIGURE_DIR = RESULTS_DIR / "figures"
FIGURE_DIR.mkdir(exist_ok=True)
plt.rcParams.update(
    {
        "figure.dpi": 130,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.15,
        "font.size": 10,
    }
)
LABELS = {
    "raw": "Raw WiLoR",
    "linear": "Linear",
    "hermite": "Hermite / SLERP",
    "moving_average": "Moving average",
    "savgol": "Savitzky–Golay",
    "mk_tcn": "MK-TCN",
    "uniform": "MK-TCN · uniform",
    "balanced": "MK-TCN · balanced",
    "vanilla_tcn": "Vanilla TCN",
    "smoothnet": "SmoothNet",
}
COLORS = {
    "mk_tcn": "#087f8c",
    "uniform": "#087f8c",
    "balanced": "#cf6a32",
    "vanilla_tcn": "#7356a8",
    "smoothnet": "#cf6a32",
    "linear": "#49566b",
    "raw": "#abb3bf",
    "hermite": "#8093a0",
    "moving_average": "#8eaa99",
    "savgol": "#ad9e80",
}
REPORT = ["<h1>Hand refinement: results explorer</h1>"]


def label(method):
    return LABELS.get(method, method.replace("_", " "))


def note(text):
    content = f'<p class="note">{html.escape(text)}</p>'
    REPORT.append(content)
    display(HTML(content))


def show_table(title, table, higher=()):
    numeric = table.select_dtypes(include="number").columns
    formats = {
        c: ("{:,.0f}" if pd.api.types.is_integer_dtype(table[c]) else "{:,.2f}") for c in numeric
    }
    styled = table.style.format(formats, na_rep="—")
    for column in numeric:
        if not any(symbol in str(column) for symbol in ("↓", "↑", "Δ")):
            continue
        values = table[column].dropna()
        if len(values) and values.nunique() > 1:
            best = values.max() if column in higher else values.min()
            styled = styled.map(
                lambda v, best=best: (
                    "background-color:#d9eee8;font-weight:600" if pd.notna(v) and v == best else ""
                ),
                subset=[column],
            )
    styled = styled.set_table_styles(
        [
            {"selector": "th", "props": [("text-align", "left"), ("padding", "9px")]},
            {
                "selector": "td",
                "props": [("padding", "8px"), ("border-bottom", "1px solid #e7eaf0")],
            },
        ]
    )
    REPORT.append(f"<h2>{html.escape(title)}</h2>" + styled.to_html())
    display(HTML(f"<h3>{html.escape(title)}</h3>"))
    display(styled)


def show_figure(title, figure, filename):
    figure.tight_layout()
    figure.savefig(FIGURE_DIR / filename, bbox_inches="tight")
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", bbox_inches="tight")
    encoded = base64.b64encode(buffer.getvalue()).decode()
    REPORT.append(
        f'<h2>{html.escape(title)}</h2><img alt="{html.escape(title)}" '
        f'src="data:image/png;base64,{encoded}">'
    )
    display(figure)
    plt.close(figure)


selected = summary[summary.subset == SUBSET].set_index("method").sort_values("mpjpe20")
if selected.empty:
    raise ValueError(f"No rows for subset {SUBSET!r}; inspect summary.csv")
ORDER = selected.index.tolist()

# %% [markdown]
# ## 1. What is being compared?
# Green cells identify the best displayed value within each metric, not statistical
# significance. Lower errors are better; higher PCK and coverage are better.

# %%
recording_count = recordings.recording.nunique()
subject_names = sorted(recordings.subject.unique())
note(
    f"Results: {RESULTS_DIR.relative_to(ROOT)} | split: {metadata.get('split', 'unknown')} | "
    f"{recording_count} recording(s) | subjects: {', '.join(subject_names)} | subset: {SUBSET}."
)
note(
    "MPJPE20 measures wrist-relative finger pose; global wrist translation is not refined. "
    "Each hand is averaged within its recording, then recordings receive equal weight."
)
if recording_count < 2:
    note(
        "Only one recording is available. These are descriptive comparisons. A recording bootstrap "
        "cannot estimate between-recording uncertainty; confidence-interval whiskers are omitted."
    )
if metadata.get("test_exposure"):
    note(metadata["test_exposure"] + ".")
if SUBSET != "detected":
    note(
        "Raw WiLoR has no reconstructed outputs and is excluded from this table. "
        "Compare it fairly in the detected-frame table below."
    )

# %% [markdown]
# ## 2. Main comparison
# Position, motion fidelity and anatomy are separate outcomes. Avoid combining
# millimetres, millimetres/second and millimetres/second² into one score.

# %%
main = selected[
    ["mpjpe20", "fingertip_mpjpe", "pck20", "velocity", "acceleration", "bone_error"]
].copy()
if REFERENCE in selected.index:
    main.insert(1, "Δ vs linear (mm)", main.mpjpe20 - selected.loc[REFERENCE, "mpjpe20"])
main = main.rename(
    index=label,
    columns={
        "mpjpe20": "Pose ↓ mm",
        "fingertip_mpjpe": "Tips ↓ mm",
        "pck20": "PCK20 ↑ %",
        "velocity": "Velocity ↓ mm/s",
        "acceleration": "Accel. ↓ mm/s²",
        "bone_error": "Bone ↓ mm",
    },
)
show_table(f"{SUBSET.title()} support: main metrics", main, higher=("PCK20 ↑ %",))
fig, axes = plt.subplots(1, 2, figsize=(13, max(4, len(ORDER) * 0.45)))
for ax, metric, title in zip(
    axes, ("mpjpe20", "acceleration"), ("Pose error (mm) ↓", "Acceleration error (mm/s²) ↓")
):
    values = selected.loc[ORDER, metric]
    ax.barh([label(m) for m in ORDER], values, color=[COLORS.get(m, "#4774ad") for m in ORDER])
    ax.invert_yaxis()
    ax.set_xlabel(title)
    ax.set_title(title)
    ax.margins(x=0.18)
    for i, value in enumerate(values):
        if np.isfinite(value):
            ax.text(value, i, f"  {value:,.2f}", va="center", fontsize=9)
show_figure("Accuracy and temporal fidelity", fig, "accuracy_motion.png")

# %% [markdown]
# ## 3. Detected frames versus gap reconstruction
# Each panel compares methods on the same subset. Different panels contain
# different frames, so their values are not paired method comparisons.

# %%
detected = summary[summary.subset == "detected"].set_index("method")
show_table(
    "Detected frames: includes raw WiLoR",
    detected[["mpjpe20", "fingertip_mpjpe", "acceleration"]]
    .sort_values("mpjpe20")
    .rename(
        index=label,
        columns={
            "mpjpe20": "Pose ↓ mm",
            "fingertip_mpjpe": "Tips ↓ mm",
            "acceleration": "Accel. ↓ mm/s²",
        },
    ),
)
subsets = ["detected", "gap_1_3", "gap_4_5", "gap_6_10"]
fig, axes = plt.subplots(1, 4, figsize=(17, max(4, len(ORDER) * 0.42)), sharey=True)
counts = tracks.groupby(["method", "subset"])["frames"].sum()
for ax, subset in zip(axes, subsets):
    rows = summary[summary.subset == subset].set_index("method").reindex(ORDER)
    ax.barh(
        [label(m) for m in ORDER], rows.mpjpe20, color=[COLORS.get(m, "#4774ad") for m in ORDER]
    )
    count = counts.get((REFERENCE, subset), 0)
    ax.set_title(f"{subset.replace('_', ' ')}\n{count:,} eligible hand-frames")
    ax.set_xlabel("Pose error (mm) ↓")
    if not rows.mpjpe20.notna().any():
        ax.text(0.5, 0.5, "No eligible frames", transform=ax.transAxes, ha="center")
axes[0].invert_yaxis()
show_figure("Reconstruction by gap length", fig, "gap_lengths.png")
note(
    "Gap counts are eligible hand-frames for linear interpolation, not independent recordings. "
    "The common support rule may include only part of a missing run. A dash means no estimate, not zero error."
)

# %% [markdown]
# ## 4. Paired differences and uncertainty
# Negative position-error differences favour the method over linear interpolation.
# Whiskers are paired 95% recording-bootstrap intervals, where at least two recordings exist.

# %%
delta = (
    paired[
        (paired.subset == SUBSET) & (paired.metric == "mpjpe20") & (paired.reference == REFERENCE)
    ]
    .copy()
    .sort_values("difference")
)
if len(delta):
    fig, ax = plt.subplots(figsize=(10, max(3, len(delta) * 0.5)))
    for i, row in enumerate(delta.itertuples()):
        color = COLORS.get(row.method, "#4774ad")
        if row.recordings >= 2:
            ax.plot([row.lo, row.hi], [i, i], color=color, lw=3)
        ax.scatter(row.difference, i, color=color, s=55)
    ax.set_yticks(range(len(delta)), [label(m) for m in delta.method])
    ax.invert_yaxis()
    ax.axvline(0, color="#303a49", linestyle="--", lw=1)
    ax.set_xlabel("MPJPE20 difference from linear (mm): negative = lower error")
    show_figure("Paired method differences", fig, "paired_differences.png")
    interval_table = delta.set_index("method")[["difference", "lo", "hi", "recordings"]].copy()
    interval_table.loc[interval_table.recordings < 2, ["lo", "hi"]] = np.nan
    show_table(
        "Paired differences (CI omitted when fewer than two recordings)",
        interval_table.rename(
            index=label,
            columns={
                "difference": "Δ pose ↓ mm",
                "lo": "95% CI low",
                "hi": "95% CI high",
                "recordings": "Recording pairs",
            },
        ),
    )
else:
    note(f"No paired MPJPE20 rows are available for {SUBSET} versus {REFERENCE}.")

# %% [markdown]
# ## 5. Coverage and subjects
# Coverage uses each method's native support and includes GT frames from excluded
# tracks in its denominator. This denominator differs from the common-support accuracy table.

# %%
coverage_table = coverage.set_index("method").rename(
    index=label,
    columns={
        "gt_frames": "GT hand-frames",
        "valid_outputs": "Valid outputs",
        "unsupported_frames": "Unsupported",
        "coverage_percent": "Coverage ↑ %",
    },
)
# Counts are context, not scores to minimize or maximize.
show_table(
    "Native output coverage before track exclusions",
    coverage_table[["Coverage ↑ %"]],
    higher=("Coverage ↑ %",),
)
display(coverage_table[["GT hand-frames", "Valid outputs", "Unsupported"]])
REPORT.append(coverage_table[["GT hand-frames", "Valid outputs", "Unsupported"]].to_html())
by_subject = subjects[subjects.subset == SUBSET].pivot(
    index="method", columns="subject", values="mpjpe20"
)
show_table("Pose error by subject (mm) ↓", by_subject.reindex(ORDER).rename(index=label))

# %% [markdown]
# ## 6. PCK, anatomy and robustness
# PCK curves show performance at several tolerances. World-relative temporal errors
# compensate for camera rotation during evaluation; the model still uses camera-aligned input.

# %%
fig, ax = plt.subplots(figsize=(10, 4))
thresholds = [5, 10, 20, 30, 50]
for method in ORDER:
    ax.plot(
        thresholds,
        selected.loc[method, [f"pck{t}" for t in thresholds]],
        marker="o",
        label=label(method),
        color=COLORS.get(method, "#4774ad"),
    )
ax.set(xlabel="Distance threshold (mm)", ylabel="PCK (%) ↑", ylim=(0, 102), xticks=thresholds)
ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
show_figure("PCK across distance thresholds", fig, "pck.png")
show_table(
    "Anatomy and camera-motion diagnostics",
    selected[
        [
            "bone_error",
            "bone_variation",
            "gt_bone_variation",
            "world_velocity",
            "world_acceleration",
        ]
    ].rename(
        index=label,
        columns={
            "bone_error": "Bone error ↓ mm",
            "bone_variation": "Bone SD mm",
            "gt_bone_variation": "GT bone SD mm",
            "world_velocity": "World vel. ↓ mm/s",
            "world_acceleration": "World accel. ↓ mm/s²",
        },
    ),
)
note(
    "Bone SD is a diagnostic, not a score to minimize: compare it with GT bone SD and bone-length error."
)
stratum_names = [
    "confidence_low",
    "confidence_medium",
    "confidence_high",
    "speed_low",
    "speed_medium",
    "speed_high",
]
robust = summary[summary.subset.isin(stratum_names)].pivot(
    index="method", columns="subset", values="mpjpe20"
)
if len(robust):
    show_table(
        "Robustness: pose error (mm) ↓ within training-defined bins",
        robust.reindex(index=ORDER, columns=stratum_names).rename(index=label),
    )

# %% [markdown]
# ## External occlusion analysis
# Object/other-hand labels are geometry-derived depth proxies. They do not measure
# same-hand self-visibility. Unknown and near-contact cases remain separate.

# %%
occlusion_subsets = ["clear_detected", "occluded_detected", "clear_missing", "occluded_missing"]
occlusion_rows = summary[summary.subset.isin(occlusion_subsets)]
if len(occlusion_rows):
    cross = occlusion_rows.pivot(index="method", columns="subset", values="mpjpe20")
    show_table(
        "Pose error by external occlusion and detector availability (mm) ↓",
        cross.reindex(columns=occlusion_subsets).rename(index=label),
    )
    count_path = RESULTS_DIR / "occlusion_counts.csv"
    if count_path.exists():
        group_counts = pd.read_csv(count_path)
        reference_counts = group_counts[group_counts.method == REFERENCE].set_index("subset")
        display(reference_counts[["eligible_hand_frames", "recordings_with_frames"]])
        REPORT.append(
            reference_counts[["eligible_hand_frames", "recordings_with_frames"]].to_html()
        )
    severity_names = [
        "object_occluded",
        "other_hand_occluded",
        "externally_clear",
        "occlusion_mild",
        "occlusion_moderate",
        "occlusion_severe",
        "occlusion_unknown",
    ]
    source = summary[summary.subset.isin(severity_names)].pivot(
        index="method", columns="subset", values="mpjpe20"
    )
    show_table(
        "Source and severity: pose error (mm) ↓",
        source.reindex(columns=severity_names).rename(index=label),
    )
    note(
        "Object and other-hand labels may overlap. Externally clear means neither external mesh "
        "blocks the ray, not that the joint is free of self-occlusion. Severity bins require complete "
        "known, in-frame labels. Compare methods within a column, not across different frame subsets."
    )
else:
    note(
        "This evaluation has no per-source occlusion tables. Annotate the paired data and rerun evaluation to add them."
    )

# %% [markdown]
# ## 7. Training curves and recording-level detail
# Validation curves explain checkpoint selection. They do not measure test performance.

# %%
histories = []
settings = []
for checkpoint_path in metadata.get("checkpoints", []):
    path = Path(checkpoint_path)
    path = path if path.is_absolute() else ROOT / path
    selection_path = path.parent.parent / "selected" / f"{path.parent.name}.json"
    if selection_path.exists():
        choice = json.loads(selection_path.read_text())
        config = choice.get("config", {})
        settings.append(
            {
                "Model": label(path.parent.name),
                "Search val. pose ↓ mm": choice.get("search_val_mpjpe20"),
                "Receptive field": config.get("receptive_field"),
                "Hidden width": config.get("hidden"),
                "Learning rate": f"{config.get('lr', float('nan')):.1e}",
                "Dropout": config.get("dropout"),
                "Vel. weight": config.get("velocity_weight"),
                "Accel. weight": config.get("acceleration_weight"),
                "Bone weight": config.get("bone_weight"),
            }
        )
    history = path.parent / "history.json"
    if history.exists():
        histories.append((path.parent.name, pd.DataFrame(json.loads(history.read_text()))))
if settings:
    show_table("Validation-selected training settings", pd.DataFrame(settings).set_index("Model"))
if histories:
    fig, ax = plt.subplots(figsize=(11, 4))
    for method, history in histories:
        ax.plot(
            history.epoch,
            history.val_mpjpe20,
            label=label(method),
            color=COLORS.get(method, "#4774ad"),
        )
        best = history.loc[history.val_mpjpe20.idxmin()]
        ax.scatter(best.epoch, best.val_mpjpe20, color=COLORS.get(method, "#4774ad"), zorder=3)
    ax.set(
        xlabel="Epoch",
        ylabel="Validation MPJPE20 (mm) ↓",
        title="Dots mark the best validation epoch",
    )
    ax.legend(frameon=False)
    show_figure("Validation training curves", fig, "training.png")
else:
    note(
        "Training histories were not found beside the saved checkpoints; result tables remain usable."
    )
per_recording = recordings[recordings.subset == SUBSET].pivot(
    index="recording", columns="method", values="mpjpe20"
)
show_table(
    "Recording-level pose error (mm) ↓", per_recording.reindex(columns=ORDER).rename(columns=label)
)
note(
    "All metric values come from saved evaluation CSVs. These charts neither retrain models nor "
    "select a model using test scores. Consult the run metadata for training budgets and corpus scope."
)

# %% [markdown]
# ## 8. Save a readable report
# The HTML file is self-contained, including figures; it can be opened without Jupyter or a network connection.

# %%
css = """body{font:15px/1.6 system-ui,sans-serif;color:#243247;max-width:1250px;margin:40px auto;padding:0 24px}
h1,h2{line-height:1.2}h2{margin-top:42px}table{border-collapse:collapse;max-width:100%;font-size:13px}
th,td{padding:8px;text-align:right;border-bottom:1px solid #e7eaf0}th:first-child{text-align:left}
img{max-width:100%;height:auto}.note{background:#f0f5f8;padding:12px 16px;border-left:4px solid #087f8c}
section{overflow-x:auto}thead{background:#f3f5f8}"""
report_path = RESULTS_DIR / "report.html"
report_path.write_text(
    '<!doctype html><html lang="en"><meta charset="utf-8">'
    '<meta name="viewport" content="width=device-width,initial-scale=1">'
    "<title>Hand refinement results</title><style>"
    + css
    + "</style><body>"
    + "".join("<section>" + block + "</section>" for block in REPORT)
    + "</body></html>"
)
print(f"Saved readable report: {report_path}")
print(f"Saved figures: {FIGURE_DIR}")
