#!/usr/bin/env python3
"""
metrics.py

Compute summary metrics and publication-style figures from a scored evaluation CSV
for the GroundTruth final project.

Expected input columns (the script is tolerant to some missing fields):
- question
- module
- topic
- mode
- backend
- expected_doc
- expected_page
- top1_doc, top1_page, top2_doc, top2_page, top3_doc, top3_page
- top1_score, top2_score, top3_score
- recall_hit
- abstained
- answer
- latency_sec
- groundedness_manual_1to5
- accuracy_manual
- notes

Outputs:
- summary_by_mode.csv
- summary_by_topic.csv
- paired_accuracy_summary.csv
- summary_report.txt
- several PNG/SVG figures
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

try:
    # matplotlib is optional in this project. The script still computes all
    # tabular outputs even if plotting is unavailable in the current Python
    # environment.
    plt = importlib.import_module("matplotlib.pyplot")
except ModuleNotFoundError:
    # If matplotlib is missing, plotting functions will simply no-op and the
    # rest of the metrics pipeline will continue to run.
    plt = None


# Helpers
def coerce_numeric(series: pd.Series) -> pd.Series:
    # Convert a pandas Series to numeric values while coercing invalid entries
    # to NaN. This is useful for user-edited CSV files where numeric columns
    # may contain blanks or text.
    return pd.to_numeric(series, errors="coerce")


def coerce_binary(series: pd.Series) -> pd.Series:
    """Convert common truthy/falsy values to 0/1 floats; preserve NaN."""
    # If the series itself is missing, return it unchanged. This keeps the
    # function tolerant to optional columns.
    if series is None:
        return series

    # Map common representations of yes/no, true/false, and 1/0 into numeric
    # binary values so downstream aggregation (mean, rates) behaves cleanly.
    mapping = {
        "1": 1.0,
        "0": 0.0,
        "true": 1.0,
        "false": 0.0,
        "yes": 1.0,
        "no": 0.0,
        "y": 1.0,
        "n": 0.0,
        "t": 1.0,
        "f": 0.0,
        True: 1.0,
        False: 0.0,
        1: 1.0,
        0: 0.0,
    }

    out = []

    # Process each value one by one so we can preserve NaN explicitly and handle
    # mixed-type CSV input robustly.
    for val in series:
        if pd.isna(val):
            out.append(np.nan)
        else:
            out.append(mapping.get(str(val).strip().lower(), np.nan))

    # Return a float Series so NaN values remain representable.
    return pd.Series(out, index=series.index, dtype="float64")


def ensure_columns(df: pd.DataFrame, cols: Iterable[str]) -> None:
    # Check that all required columns are present before the analysis starts.
    # Failing early here produces a much clearer error than letting the script
    # crash later in the aggregation pipeline.
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def mode_sort_key(mode: str) -> tuple[int, str]:
    # Define a stable presentation order for known evaluation modes. This keeps
    # tables and plots consistent across runs and prevents arbitrary alphabetical
    # ordering from making outputs harder to compare.
    priority = {
        "rag_local": 0,
        "rag_openai": 1,
        "rag_ollama": 2,
        "baseline": 3,
        "baseline_openai": 4,
        "baseline_ollama": 5,
    }
    return (priority.get(str(mode), 99), str(mode))


def save_bar_chart(
    values: pd.Series,
    ylabel: str,
    out_png: Path,
    out_svg: Path,
    xlabel_rotation: int = 20,
    annotate: bool = True,
) -> None:
    # If matplotlib is unavailable, skip plotting silently while still
    # preserving the rest of the pipeline.
    if plt is None:
        return

    # Drop missing values so the plot only reflects valid observations.
    values = values.dropna()

    # Create a single-axis figure sized appropriately for report-ready export.
    fig, ax = plt.subplots(figsize=(7.0, 4.2))

    # Standard bar chart for one metric across categories.
    ax.bar(values.index.astype(str), values.values)

    # Label the y-axis and omit a redundant x-axis label.
    ax.set_ylabel(ylabel)
    ax.set_xlabel("")

    # Rotate x-axis labels slightly so mode names remain readable.
    ax.tick_params(axis="x", rotation=xlabel_rotation)

    # Use a cleaner, journal-style axis appearance by hiding the top/right spines.
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Add a light horizontal grid to support visual comparison without clutter.
    ax.grid(axis="y", alpha=0.25, linewidth=0.7)

    # Optionally annotate each bar with its numeric value.
    if annotate:
        for i, v in enumerate(values.values):
            ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)

    # Tight layout reduces clipping risk for labels during export.
    fig.tight_layout()

    # Save both raster and vector formats for flexible downstream use.
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_svg, bbox_inches="tight")
    plt.close(fig)


def save_boxplot(
    series_by_group: list[pd.Series],
    labels: list[str],
    ylabel: str,
    out_png: Path,
    out_svg: Path,
) -> None:
    # Skip plotting if matplotlib is unavailable.
    if plt is None:
        return

    # Create a single boxplot figure for grouped distributions, typically used
    # here for latency comparisons by mode.
    fig, ax = plt.subplots(figsize=(7.0, 4.2))

    # Draw one box per group with explicit tick labels.
    ax.boxplot(series_by_group, tick_labels=labels, patch_artist=False)

    ax.set_ylabel(ylabel)
    ax.set_xlabel("")

    # Keep the same visual style used in the bar charts.
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linewidth=0.7)

    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_svg, bbox_inches="tight")
    plt.close(fig)


def save_grouped_bar_chart(
    df: pd.DataFrame, out_png: Path, out_svg: Path, ylabel: str
) -> None:
    """Grouped bar chart from a 2D dataframe: index on x, columns as groups."""
    # Skip plotting if matplotlib is unavailable.
    if plt is None:
        return

    # If there is no data to plot, return cleanly.
    if df.empty:
        return

    # Build a moderately wide figure for topic-by-mode comparisons.
    fig, ax = plt.subplots(figsize=(8.5, 4.8))

    # x positions for grouped bars.
    x = np.arange(len(df.index))

    # Number of columns controls how many bars appear within each topic group.
    ncols = len(df.columns)

    # Set a reasonable bar width that adapts to the number of grouped series.
    width = min(0.8 / max(ncols, 1), 0.35)

    # Plot one set of bars per dataframe column.
    for i, col in enumerate(df.columns):
        vals = df[col].values
        ax.bar(x + (i - (ncols - 1) / 2) * width, vals, width=width, label=str(col))

    # Configure x-axis ticks and labels.
    ax.set_xticks(x)
    ax.set_xticklabels(df.index.astype(str), rotation=25, ha="right")
    ax.set_ylabel(ylabel)

    # Keep styling consistent with the other figures.
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linewidth=0.7)
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_svg, bbox_inches="tight")
    plt.close(fig)


# Main analysis


def main() -> None:
    # Build the command-line interface. The script supports an optional input
    # file path and an optional output directory.
    parser = argparse.ArgumentParser(
        description="Compute summary metrics and figures from evaluation CSV."
    )
    parser.add_argument("--input", default=None, help="Path to scored evaluation CSV.")
    parser.add_argument(
        "--outdir",
        default="analysis_outputs",
        help="Directory for output tables/plots.",
    )
    args = parser.parse_args()

    # Resolve paths relative to the script location so the script can be run
    # reliably from the project root or from inside the evaluation folder.
    script_dir = Path(__file__).resolve().parent

    # If no input is provided, default to eval_results_scored.csv next to the script.
    input_path = (
        Path(args.input) if args.input else script_dir / "eval_results_scored.csv"
    )

    # Resolve the output directory. If a relative path is provided, make it
    # relative to the script directory for consistency.
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = script_dir / outdir
    outdir.mkdir(parents=True, exist_ok=True)

    # Load the scored evaluation CSV into a DataFrame.
    df = pd.read_csv(input_path)

    # Validate that the minimum required columns exist.
    ensure_columns(df, ["question", "mode", "latency_sec", "accuracy_manual"])

    # Clean / normalize core columns
    #
    # Ensure topic and module always exist so grouping logic remains robust even
    # if the evaluation CSV was created without those fields.
    if "topic" not in df.columns:
        df["topic"] = "Unspecified"
    if "module" not in df.columns:
        df["module"] = "Unspecified"

    # Normalize and coerce the core numeric / categorical fields.
    df["mode"] = df["mode"].astype(str).str.strip()
    df["latency_sec"] = coerce_numeric(df["latency_sec"])
    df["accuracy_manual"] = coerce_numeric(df["accuracy_manual"])

    # Groundedness is optional, because some baseline rows may intentionally
    # leave it blank.
    if "groundedness_manual_1to5" in df.columns:
        df["groundedness_manual_1to5"] = coerce_numeric(df["groundedness_manual_1to5"])
    else:
        df["groundedness_manual_1to5"] = np.nan

    # Recall@3 is optional until the user has labeled expected_doc/expected_page
    # and populated recall results.
    if "recall_hit" in df.columns:
        df["recall_hit"] = coerce_binary(df["recall_hit"])
    else:
        df["recall_hit"] = np.nan

    # Abstention is also optional depending on the evaluation script version.
    if "abstained" in df.columns:
        df["abstained"] = coerce_binary(df["abstained"])
    else:
        df["abstained"] = np.nan

    # Backfill backend if it is not present so downstream summaries can still
    # run cleanly.
    if "backend" not in df.columns:
        df["backend"] = "unknown"

    # Sort modes consistently
    #
    # Convert mode into an ordered categorical so summaries and plots follow a
    # stable, meaningful order.
    mode_order = sorted(df["mode"].dropna().unique().tolist(), key=mode_sort_key)
    df["mode"] = pd.Categorical(df["mode"], categories=mode_order, ordered=True)
    df = df.sort_values(["mode", "topic", "question"]).reset_index(drop=True)

    # Summary by mode
    #
    # This is the main top-level table for the report. It aggregates question
    # count, accuracy, groundedness, latency, recall, and abstention rate by mode.
    summary_by_mode = (
        df.groupby("mode", observed=False)
        .apply(
            lambda g: pd.Series(
                {
                    "n_rows": len(g),
                    "n_questions": g["question"].nunique(),
                    "mean_accuracy": g["accuracy_manual"].mean(),
                    "std_accuracy": g["accuracy_manual"].std(ddof=1),
                    "mean_groundedness": g["groundedness_manual_1to5"].mean(),
                    "std_groundedness": g["groundedness_manual_1to5"].std(ddof=1),
                    "mean_latency_sec": g["latency_sec"].mean(),
                    "median_latency_sec": g["latency_sec"].median(),
                    "p95_latency_sec": (
                        g["latency_sec"].quantile(0.95)
                        if g["latency_sec"].notna().any()
                        else np.nan
                    ),
                    "recall_at_3": g["recall_hit"].mean(),
                    "recall_labeled_rows": g["recall_hit"].notna().sum(),
                    "abstention_rate": g["abstained"].mean(),
                }
            )
        )
        .reset_index()
    )
    summary_by_mode.to_csv(outdir / "summary_by_mode.csv", index=False)

    # Summary by topic and mode
    #
    # This table supports more fine-grained analysis of how performance varies
    # across topics and retrieval/generation modes.
    summary_by_topic = (
        df.groupby(["topic", "mode"], observed=False)
        .apply(
            lambda g: pd.Series(
                {
                    "n_rows": len(g),
                    "mean_accuracy": g["accuracy_manual"].mean(),
                    "mean_groundedness": g["groundedness_manual_1to5"].mean(),
                    "mean_latency_sec": g["latency_sec"].mean(),
                    "recall_at_3": g["recall_hit"].mean(),
                }
            )
        )
        .reset_index()
        .sort_values(["topic", "mode"])
    )
    summary_by_topic.to_csv(outdir / "summary_by_topic.csv", index=False)

    # Paired question-level comparison (accuracy)
    #
    # Pivot the dataframe so that each question becomes one row with separate
    # columns for each mode. This supports paired comparison between a RAG mode
    # and a baseline mode on the same question set.
    paired = df.pivot_table(
        index=["question", "topic"],
        columns="mode",
        values="accuracy_manual",
        aggfunc="mean",
    ).reset_index()

    # Identify available rag_* and baseline* columns dynamically so the script
    # works across slightly different evaluation configurations.
    rag_candidates = [c for c in paired.columns if str(c).startswith("rag_")]
    baseline_candidates = [c for c in paired.columns if str(c).startswith("baseline")]

    if rag_candidates and baseline_candidates:
        # Use first rag mode + first baseline mode for simple comparison.
        # This keeps the script generic while still producing a clean summary.
        rag_col = rag_candidates[0]
        baseline_col = baseline_candidates[0]

        # Compute per-question gain in manual accuracy for RAG over baseline.
        paired["accuracy_gain_rag_minus_baseline"] = (
            paired[rag_col] - paired[baseline_col]
        )

        # Summarize the paired comparison in one small table for the report.
        paired_summary = pd.DataFrame(
            {
                "rag_mode": [rag_col],
                "baseline_mode": [baseline_col],
                "mean_rag_accuracy": [paired[rag_col].mean()],
                "mean_baseline_accuracy": [paired[baseline_col].mean()],
                "mean_accuracy_gain": [
                    paired["accuracy_gain_rag_minus_baseline"].mean()
                ],
                "median_accuracy_gain": [
                    paired["accuracy_gain_rag_minus_baseline"].median()
                ],
                "n_paired_questions": [
                    paired[[rag_col, baseline_col]].dropna().shape[0]
                ],
            }
        )
        paired_summary.to_csv(outdir / "paired_accuracy_summary.csv", index=False)
        paired.to_csv(outdir / "paired_accuracy_by_question.csv", index=False)
    else:
        # If a clean RAG vs baseline pairing is not available, store an empty
        # dataframe and skip the paired-summary section later.
        paired_summary = pd.DataFrame()

    # Figures
    # 1. Mean accuracy by mode
    #
    # This is usually the most important headline figure in the Results section.
    acc_series = summary_by_mode.set_index("mode")["mean_accuracy"]
    save_bar_chart(
        acc_series,
        ylabel="Mean manual accuracy",
        out_png=outdir / "fig_accuracy_by_mode.png",
        out_svg=outdir / "fig_accuracy_by_mode.svg",
    )

    # 2. Mean groundedness by mode (drop modes without scored groundedness)
    #
    # Groundedness is typically only meaningful for RAG-style rows where evidence
    # is available for evaluation.
    gr_series = summary_by_mode.set_index("mode")["mean_groundedness"].dropna()
    if not gr_series.empty:
        save_bar_chart(
            gr_series,
            ylabel="Mean groundedness (1–5)",
            out_png=outdir / "fig_groundedness_by_mode.png",
            out_svg=outdir / "fig_groundedness_by_mode.svg",
        )

    # 3. Mean Recall@3 by mode
    #
    # This figure only appears when recall labels have been provided.
    rec_series = summary_by_mode.set_index("mode")["recall_at_3"].dropna()
    if not rec_series.empty:
        save_bar_chart(
            rec_series,
            ylabel="Recall@3",
            out_png=outdir / "fig_recall_by_mode.png",
            out_svg=outdir / "fig_recall_by_mode.svg",
        )

    # 4. Latency boxplot by mode
    #
    # Latency distributions are more informative as boxplots than as means alone,
    # because they reveal spread and potential outliers.
    latency_groups = []
    latency_labels = []
    for mode in mode_order:
        g = df.loc[df["mode"] == mode, "latency_sec"].dropna()
        if len(g) > 0:
            latency_groups.append(g)
            latency_labels.append(str(mode))
    if latency_groups:
        save_boxplot(
            latency_groups,
            latency_labels,
            ylabel="Latency (s)",
            out_png=outdir / "fig_latency_boxplot_by_mode.png",
            out_svg=outdir / "fig_latency_boxplot_by_mode.svg",
        )

    # 5. Topic-level accuracy chart (if more than one topic)
    #
    # This chart is only useful when multiple topics are present.
    topic_accuracy = summary_by_topic.pivot(
        index="topic", columns="mode", values="mean_accuracy"
    ).dropna(how="all")
    if topic_accuracy.shape[0] >= 2:
        save_grouped_bar_chart(
            topic_accuracy,
            out_png=outdir / "fig_accuracy_by_topic_and_mode.png",
            out_svg=outdir / "fig_accuracy_by_topic_and_mode.svg",
            ylabel="Mean manual accuracy",
        )

    # Plain-text report
    #
    # Build a lightweight text summary that can be inspected quickly without
    # opening CSV files or plots.
    lines = []
    lines.append("GROUNDTRUTH EVALUATION SUMMARY")
    lines.append("=" * 32)
    lines.append("")
    lines.append(f"Input file: {input_path}")
    lines.append(f"Rows analyzed: {len(df)}")
    lines.append(f"Unique questions: {df['question'].nunique()}")
    lines.append(f"Modes: {', '.join([str(m) for m in mode_order])}")
    lines.append("")

    lines.append("Summary by mode")
    lines.append("-" * 16)
    lines.append(summary_by_mode.to_string(index=False))
    lines.append("")

    # Include paired comparison only if it was successfully created.
    if not paired_summary.empty:
        lines.append("Paired RAG vs baseline accuracy summary")
        lines.append("-" * 35)
        lines.append(paired_summary.to_string(index=False))
        lines.append("")

    lines.append("Output files")
    lines.append("-" * 12)
    for path in sorted(outdir.iterdir()):
        lines.append(f"- {path.name}")

    # Write the plain-text report to disk.
    (outdir / "summary_report.txt").write_text("\n".join(lines), encoding="utf-8")

    # Final CLI output for the user.
    print(f"Analysis complete. Outputs saved to: {outdir.resolve()}")
    if plt is None:
        print(
            "Note: matplotlib is not installed for this Python interpreter, so figure files were skipped."
        )
    print("Created:")
    for path in sorted(outdir.iterdir()):
        print(f" - {path.name}")


if __name__ == "__main__":
    main()
