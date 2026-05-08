"""Output writers for layerwise distance extraction."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from distance_extraction.config import DEFAULT_METRICS, MetricName
from distance_extraction.analysis import LayerwiseDistanceResult

METRIC_DISPLAY = {
    "raw_l2": "L2",
    "centered_l2": "Centered L2",
    "raw_cosine": "Cosine distance",
    "centered_cosine": "Centered cosine distance",
}

STAT_STYLES = {
    "min": {"linestyle": "--", "marker": "o"},
    "mean": {"linestyle": "-.", "marker": "s"},
    "median": {"linestyle": "-", "marker": "^"},
    "max": {"linestyle": ":", "marker": "D"},
}


def write_csv_outputs(result: LayerwiseDistanceResult, out_dir: str | Path) -> None:
    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result.family_summary.to_csv(output_dir / "layerwise_family_distance_summary.csv", index=False)
    result.pair_distances_long.to_csv(output_dir / "layerwise_pair_distances_long.csv", index=False)
    result.family_extrema.to_csv(output_dir / "layerwise_family_extrema.csv", index=False)
    result.pair_manifest.to_csv(output_dir / "pair_manifest.csv", index=False)


def write_readme(
    result: LayerwiseDistanceResult,
    out_dir: str | Path,
    model: str,
    metrics: tuple[MetricName, ...] = DEFAULT_METRICS,
) -> None:
    output_dir = Path(out_dir)
    with (output_dir / "README_results.txt").open("w", encoding="utf-8") as handle:
        handle.write(f"Model: {model}\n")
        handle.write(f"Extraction mode: {result.extraction_mode}\n")
        handle.write(f"Extraction description: {result.extraction_description}\n")
        handle.write(f"Distance surfaces: {', '.join(metrics)}\n")
        handle.write(f"Summary rows: {len(result.family_summary)}\n")
        handle.write(f"Tracked pair rows: {len(result.pair_distances_long)}\n")
        handle.write(f"Extrema rows: {len(result.family_extrema)}\n")


def _plot_values_for_group(summary: pd.DataFrame, pair_group: str, metric: str) -> pd.DataFrame:
    metric_rows = summary[
        (summary["pair_group"] == pair_group)
        & (summary["metric"] == metric)
    ].copy()
    if metric_rows.empty:
        return pd.DataFrame()

    layers = sorted(metric_rows["layer_index"].unique())
    rows: list[dict[str, object]] = []
    for layer in layers:
        layer_rows = metric_rows[metric_rows["layer_index"] == layer]
        sampled = layer_rows[layer_rows["pair_scope"] == "sampled_pairs"]
        designed = layer_rows[layer_rows["pair_scope"] == "designed_pairs"]
        all_family = layer_rows[layer_rows["pair_scope"] == "all_family_pairs"]
        all_family_with_central = all_family[all_family["mean"].notna()]
        central = designed if not designed.empty else sampled
        if central.empty:
            central = all_family_with_central
        extrema = designed if not designed.empty else all_family
        if central.empty or extrema.empty:
            continue
        central_row = central.iloc[0]
        extrema_row = extrema.iloc[0]
        rows.append(
            {
                "layer_index": int(layer),
                "layer_type": str(central_row["layer_type"]),
                "min": float(extrema_row["min"]),
                "mean": float(central_row["mean"]),
                "median": float(central_row["median"]),
                "max": float(extrema_row["max"]),
            }
        )
    return pd.DataFrame(rows)


def write_metric_plots(
    result: LayerwiseDistanceResult,
    out_dir: str | Path,
    metrics: tuple[MetricName, ...] = DEFAULT_METRICS,
) -> None:
    """Write one four-stat line chart per model-local pair group and metric."""

    output_dir = Path(out_dir)
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    summary = result.family_summary
    if summary.empty:
        return

    for pair_group in sorted(summary["pair_group"].unique()):
        for metric in metrics:
            plot_frame = _plot_values_for_group(summary, str(pair_group), metric)
            if plot_frame.empty:
                continue
            fig, ax = plt.subplots(figsize=(8, 5))
            for stat_name, style in STAT_STYLES.items():
                ax.plot(
                    plot_frame["layer_index"].to_numpy(),
                    plot_frame[stat_name].to_numpy(),
                    label=stat_name,
                    linewidth=1.8,
                    markersize=4,
                    **style,
                )
            ax.set_xlabel("Layer index (0 = embedding output)")
            ax.set_ylabel(METRIC_DISPLAY.get(metric, metric))
            ax.set_title(f"{pair_group}: {METRIC_DISPLAY.get(metric, metric)}")
            ax.grid(alpha=0.25)
            ax.legend(title="Statistic")
            fig.tight_layout()
            fig.savefig(plot_dir / f"{pair_group}_{metric}_four_stats.png", dpi=220)
            plt.close(fig)


def write_all_outputs(
    result: LayerwiseDistanceResult,
    out_dir: str | Path,
    model: str,
    metrics: tuple[MetricName, ...] = DEFAULT_METRICS,
) -> None:
    write_csv_outputs(result, out_dir)
    write_metric_plots(result, out_dir, metrics)
    write_readme(result, out_dir, model, metrics)
