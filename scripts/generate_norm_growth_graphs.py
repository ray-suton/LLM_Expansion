#!/usr/bin/env python3
"""Generate norm-growth inspect graphs from smoke-run CSV outputs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


MODEL_LABELS = {
    "gpt2": "GPT-2",
    "phi4mini": "Phi-4-mini",
    "mistral7b": "Mistral-7B",
    "gemma3_12b": "Gemma-3-12B",
}

GROUP_LABELS = {
    "mind_meaningful_32": "meaningful",
    "mind_unigram_random_32": "unigram-random",
}

GROUP_COLORS = {
    "mind_meaningful_32": "#26735d",
    "mind_unigram_random_32": "#8c4b2f",
}

METRICS = [
    ("raw_norm_mean", "Raw norm", "Mean ||h_i||"),
    ("family_centered_norm_mean", "Family-centered norm", "Mean ||h_i - c_family||"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run_root",
        default="out/pass_2026-05-06/mind_meaningful_vs_unigram_random_2model_smoke",
    )
    parser.add_argument("--out_dir", default=None)
    return parser.parse_args()


def read_summary(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def find_model_summaries(run_root: Path) -> list[tuple[str, Path]]:
    summaries: list[tuple[str, Path]] = []
    for path in sorted(run_root.glob("*_mean_pool/layerwise_prompt_norms_summary.csv")):
        slug = path.parent.name.removesuffix("_mean_pool")
        summaries.append((slug, path))
    if not summaries:
        raise FileNotFoundError(f"No summary CSVs found under {run_root}")
    return summaries


def style_axis(ax: plt.Axes) -> None:
    ax.grid(True, axis="y", color="#dddddd", linewidth=0.7)
    ax.grid(True, axis="x", color="#eeeeee", linewidth=0.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#bbbbbb")
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors="#333333", labelsize=8)


def plot_metric_for_model(
    *,
    rows: list[dict[str, str]],
    model_slug: str,
    metric: str,
    metric_title: str,
    ylabel: str,
    out_dir: Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for group, label in GROUP_LABELS.items():
        group_rows = sorted(
            [row for row in rows if row["pair_group"] == group],
            key=lambda row: int(row["layer_index"]),
        )
        if not group_rows:
            continue
        ax.plot(
            [int(row["layer_index"]) for row in group_rows],
            [float(row[metric]) for row in group_rows],
            marker="o",
            linewidth=2.2,
            markersize=4,
            color=GROUP_COLORS[group],
            label=label,
        )

    ax.set_title(f"{MODEL_LABELS.get(model_slug, model_slug)}: {metric_title}", fontsize=12)
    ax.set_xlabel("Layer")
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False)
    style_axis(ax)
    fig.tight_layout()

    path = out_dir / model_slug / f"{metric}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_overview(model_rows: list[tuple[str, list[dict[str, str]]]], out_dir: Path) -> Path:
    fig, axes = plt.subplots(
        nrows=len(model_rows),
        ncols=len(METRICS),
        figsize=(11.5, max(4.0, 3.4 * len(model_rows))),
        squeeze=False,
    )
    for row_idx, (model_slug, rows) in enumerate(model_rows):
        for col_idx, (metric, metric_title, ylabel) in enumerate(METRICS):
            ax = axes[row_idx][col_idx]
            for group, label in GROUP_LABELS.items():
                group_rows = sorted(
                    [row for row in rows if row["pair_group"] == group],
                    key=lambda row: int(row["layer_index"]),
                )
                ax.plot(
                    [int(row["layer_index"]) for row in group_rows],
                    [float(row[metric]) for row in group_rows],
                    marker="o",
                    linewidth=2.0,
                    markersize=3.5,
                    color=GROUP_COLORS[group],
                    label=label,
                )
            ax.set_title(f"{MODEL_LABELS.get(model_slug, model_slug)}: {metric_title}", fontsize=11)
            ax.set_xlabel("Layer")
            ax.set_ylabel(ylabel)
            if row_idx == 0 and col_idx == 0:
                ax.legend(frameon=False, fontsize=8)
            style_axis(ax)
    fig.tight_layout()
    path = out_dir / "norm_growth_overview.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_final_gaps(model_rows: list[tuple[str, list[dict[str, str]]]], out_dir: Path) -> Path:
    labels: list[str] = []
    raw_gaps: list[float] = []
    centered_gaps: list[float] = []
    for model_slug, rows in model_rows:
        labels.append(MODEL_LABELS.get(model_slug, model_slug))
        final_layer = max(int(row["layer_index"]) for row in rows)
        by_group = {
            row["pair_group"]: row
            for row in rows
            if int(row["layer_index"]) == final_layer
        }
        random_row = by_group["mind_unigram_random_32"]
        meaningful_row = by_group["mind_meaningful_32"]
        raw_gaps.append(float(random_row["raw_norm_mean"]) - float(meaningful_row["raw_norm_mean"]))
        centered_gaps.append(
            float(random_row["family_centered_norm_mean"])
            - float(meaningful_row["family_centered_norm_mean"])
        )

    x = range(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.bar([idx - width / 2 for idx in x], raw_gaps, width, label="raw norm gap", color="#8c4b2f")
    ax.bar(
        [idx + width / 2 for idx in x],
        centered_gaps,
        width,
        label="family-centered norm gap",
        color="#26735d",
    )
    ax.axhline(0, color="#333333", linewidth=0.9)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("unigram-random minus meaningful")
    ax.set_title("Final-layer norm gaps")
    ax.legend(frameon=False)
    style_axis(ax)
    fig.tight_layout()
    path = out_dir / "final_norm_gaps_random_minus_meaningful.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def write_readme(out_dir: Path, run_root: Path, graph_paths: list[Path]) -> None:
    lines = [
        "# Meaningful vs Unigram-Random Norm Growth Graphs",
        "",
        f"Source run root: `{run_root}`",
        "",
        "These plots compare `mind_meaningful_32` against `mind_unigram_random_32` for the full 64-prompt suite under `mean_pool`.",
        "",
        "- `raw_norm_mean`: mean raw hidden-vector norm, `||h_i||`.",
        "- `family_centered_norm_mean`: mean radius around each family's own centroid, `||h_i - c_family||`.",
        "- Gap plots use `unigram-random minus meaningful`, so positive raw gaps mean random prompts have larger raw norm; negative centered gaps mean meaningful prompts have larger centered radius.",
        "",
        "## Graphs",
        "",
    ]
    for path in graph_paths:
        rel = path.relative_to(out_dir)
        lines.append(f"- [{rel}]({rel})")
    lines.append("")
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    run_root = Path(args.run_root)
    out_dir = Path(args.out_dir) if args.out_dir else run_root / "graphs"
    out_dir.mkdir(parents=True, exist_ok=True)

    model_rows = [(slug, read_summary(path)) for slug, path in find_model_summaries(run_root)]
    graph_paths: list[Path] = []
    for model_slug, rows in model_rows:
        for metric, metric_title, ylabel in METRICS:
            graph_paths.append(
                plot_metric_for_model(
                    rows=rows,
                    model_slug=model_slug,
                    metric=metric,
                    metric_title=metric_title,
                    ylabel=ylabel,
                    out_dir=out_dir,
                )
            )
    graph_paths.append(plot_overview(model_rows, out_dir))
    graph_paths.append(plot_final_gaps(model_rows, out_dir))
    write_readme(out_dir, run_root, graph_paths)
    print(f"Wrote {len(graph_paths)} graphs to {out_dir}")


if __name__ == "__main__":
    main()
