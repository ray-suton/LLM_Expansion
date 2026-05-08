#!/usr/bin/env python3
"""Generate appendix figures from local experiment artifacts."""

from __future__ import annotations

import csv
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean

os.environ.setdefault("MPLCONFIGDIR", "/tmp/interpretability_workshop_mplconfig")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = Path(__file__).resolve().parent
APPENDIX_FIGURE_DIR = PAPER_DIR / "figures" / "appendix"

MODEL_ORDER = ["gpt2", "phi4mini", "mistral7b", "gemma3_12b"]
MODEL_LABELS = {
    "gpt2": "GPT-2",
    "phi4mini": "Phi-4-mini",
    "mistral7b": "Mistral-7B",
    "gemma3_12b": "Gemma-3-12B",
}

PAIR_LABELS = {
    "stsb_high_similarity": "STS-B high",
    "stsb_low_similarity": "STS-B low",
    "ag_news_same_topic": "AG same",
    "ag_news_cross_topic": "AG cross",
    "ag_news_random_64_stratified": "AG random all",
    "mind_news_same_category": "MIND same",
    "mind_news_random_64_category": "MIND random",
    "word_correlated": "SimLex corr.",
    "word_random": "SimLex random",
}

METRIC_LABELS = {
    "raw_l2": "raw L2 distance",
    "centered_l2": "centered L2 distance",
    "raw_cosine": "raw cosine distance",
    "centered_cosine": "centered-cosine distance",
}

TASK_PAIRS = [
    ("STS-B", "stsb_high_similarity", "stsb_low_similarity", "high similarity", "low similarity"),
    ("AG News", "ag_news_same_topic", "ag_news_cross_topic", "same topic", "cross topic"),
    ("MIND", "mind_news_same_category", "mind_news_random_64_category", "same subcat.", "subcat.-disjoint"),
    ("SimLex", "word_correlated", "word_random", "correlated", "random"),
]

CONTRAST_CENTER_LABELS = {
    "family_center": "family center",
    "contrast_center": "contrast center",
    "suite_center": "suite center",
}

CONTRAST_LABELS = {
    "stsb_low_minus_high": "STS-B\nlow - high",
    "ag_cross_minus_same": "AG News\ncross - same",
    "mind_random_minus_same": "MIND\nrandom - same",
    "simlex_random_minus_correlated": "SimLex\nrandom - corr.",
}

CONTRASTS = [
    ("stsb_low_minus_high", "STS-B", "high", "low", "high similarity", "low similarity"),
    ("ag_cross_minus_same", "AG News", "same", "cross", "same topic", "cross topic"),
    ("mind_random_minus_same", "MIND", "same", "random", "same category", "random category"),
    ("simlex_random_minus_correlated", "SimLex", "correlated", "random", "correlated", "random"),
]

COLORS = {
    "related": "#2F6F9F",
    "control": "#D98C3A",
    "all": "#5E6772",
    "green": "#3F7F5F",
    "red": "#B65454",
    "purple": "#7B5EA7",
}
LIGHT_GRAY = "#D8DEE6"


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def save_figure(fig: plt.Figure, stem: str) -> None:
    APPENDIX_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(APPENDIX_FIGURE_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(APPENDIX_FIGURE_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def model_slug_from_distance_path(path: Path) -> str:
    return path.parent.name.replace("_distance_512", "")


def normalized_curve(points: list[tuple[int, float]], grid: np.ndarray) -> np.ndarray:
    points = sorted(points)
    x = np.array([layer for layer, _ in points], dtype=float)
    y = np.array([value for _, value in points], dtype=float)
    x = x / x.max() if x.max() > 0 else x
    return np.interp(grid, x, y)


def aggregate_summary_curves(mode: str, metric: str, pair_groups: list[str]) -> dict[str, np.ndarray]:
    base = REPO_ROOT / f"out/pass_2026-04-29/external_agnews_random64_full_model_distance_{mode}"
    grid = np.linspace(0.0, 1.0, 101)
    curves: dict[str, list[np.ndarray]] = {group: [] for group in pair_groups}

    for path in sorted(base.glob("*_distance_512/layerwise_family_distance_summary.csv")):
        grouped: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for row in read_csv_rows(path):
            if row["metric"] != metric:
                continue
            if row["pair_group"] not in pair_groups:
                continue
            grouped[row["pair_group"]].append((int(row["layer_index"]), float(row["mean"])))
        for group, points in grouped.items():
            curves[group].append(normalized_curve(points, grid))

    return {
        group: np.vstack(group_curves).mean(axis=0)
        for group, group_curves in curves.items()
        if group_curves
    }


def generate_metric_sweep_all_families() -> None:
    """Plot every stored distance metric across all families and extraction modes."""

    pair_groups = list(PAIR_LABELS)
    metrics = ["raw_l2", "centered_l2", "raw_cosine", "centered_cosine"]
    modes = ["mean_pool", "last_token"]
    grid = np.linspace(0.0, 1.0, 101)

    fig, axes = plt.subplots(len(metrics), len(modes), figsize=(13.0, 11.0), sharex=True)

    for row_index, metric in enumerate(metrics):
        for col_index, mode in enumerate(modes):
            ax = axes[row_index, col_index]
            curves = aggregate_summary_curves(mode, metric, pair_groups)
            for group in pair_groups:
                if group in curves:
                    ax.plot(grid, curves[group], linewidth=1.35, label=PAIR_LABELS[group])
            if row_index == 0:
                ax.set_title(mode, loc="left", fontsize=11, weight="bold")
            if col_index == 0:
                ax.set_ylabel(METRIC_LABELS[metric])
            if row_index == len(metrics) - 1:
                ax.set_xlabel("normalized layer depth")
            ax.grid(color=LIGHT_GRAY, linewidth=0.7)
            ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.suptitle(
        "Layerwise metric sweep across all prompt families",
        fontsize=13,
        weight="bold",
        y=1.01,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save_figure(fig, "appendix_metric_sweep_all_families")


def generate_raw_l2_all_families() -> None:
    pair_groups = list(PAIR_LABELS)
    grid = np.linspace(0.0, 1.0, 101)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), sharey=False)

    for ax, mode, title in zip(axes, ["mean_pool", "last_token"], ["mean_pool", "last_token"]):
        curves = aggregate_summary_curves(mode, "raw_l2", pair_groups)
        for group in pair_groups:
            if group in curves:
                ax.plot(grid, curves[group], linewidth=1.8, label=PAIR_LABELS[group])
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
        ax.set_xlabel("normalized layer depth")
        ax.set_ylabel("mean raw L2 distance")
        ax.grid(color=LIGHT_GRAY, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.suptitle("Layerwise raw L2 expansion across prompt families", fontsize=13, weight="bold", y=1.02)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    save_figure(fig, "appendix_raw_l2_all_families")


def generate_norm_diagnostics() -> None:
    metric_columns = [
        ("raw_norm_mean", "raw norm"),
        ("family_centered_norm_mean", "family-centered radius"),
        ("global_centered_norm_mean", "global-centered radius"),
    ]
    fig, axes = plt.subplots(len(MODEL_ORDER), len(metric_columns), figsize=(11.5, 9.2), sharex=True)

    for row_index, model in enumerate(MODEL_ORDER):
        path = (
            REPO_ROOT
            / "out/pass_2026-05-05/mind_meaningful_vs_unigram_random_all_models"
            / f"{model}_mean_pool/layerwise_prompt_norms_summary.csv"
        )
        rows = read_csv_rows(path)
        final_layer = max(int(row["layer_index"]) for row in rows)
        for col_index, (metric_column, title) in enumerate(metric_columns):
            ax = axes[row_index, col_index]
            for pair_group, label, color, linestyle in [
                ("mind_meaningful_32", "meaningful", COLORS["related"], "-"),
                ("mind_unigram_random_32", "unigram-random", COLORS["control"], "--"),
            ]:
                points = [
                    (int(row["layer_index"]) / final_layer, float(row[metric_column]))
                    for row in rows
                    if row["pair_group"] == pair_group
                ]
                points.sort()
                ax.plot(
                    [point[0] for point in points],
                    [point[1] for point in points],
                    color=color,
                    linestyle=linestyle,
                    linewidth=1.7,
                    label=label,
                )
            if row_index == 0:
                ax.set_title(title, fontsize=10, weight="bold")
            if col_index == 0:
                ax.set_ylabel(MODEL_LABELS[model])
            if row_index == len(MODEL_ORDER) - 1:
                ax.set_xlabel("normalized layer depth")
            ax.grid(color=LIGHT_GRAY, linewidth=0.7)
            ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("MIND meaningful-versus-unigram-random norm diagnostics", fontsize=13, weight="bold", y=1.01)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save_figure(fig, "appendix_mind_norm_diagnostics")


def generate_raw_l2_task_comparisons() -> None:
    generate_task_comparisons(
        metric="raw_l2",
        mode="mean_pool",
        stem="appendix_raw_l2_task_comparisons",
        figure_title="Raw L2 semantic, topic, and lexical comparisons",
        ylabel="mean raw L2 distance",
    )


def generate_task_comparisons(metric: str, mode: str, stem: str, figure_title: str, ylabel: str) -> None:
    grid = np.linspace(0.0, 1.0, 101)
    curves = aggregate_summary_curves(mode, metric, [group for _, a, b, _, _ in TASK_PAIRS for group in (a, b)])
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.0))
    axes = axes.ravel()

    for ax, (task_title, related_group, control_group, related_label, control_label) in zip(axes, TASK_PAIRS):
        ax.plot(grid, curves[related_group], color=COLORS["related"], linewidth=2.1, label=related_label)
        ax.plot(grid, curves[control_group], color=COLORS["control"], linewidth=2.1, linestyle="--", label=control_label)
        ax.set_title(task_title, loc="left", fontsize=11, weight="bold")
        ax.set_xlabel("normalized layer depth")
        ax.set_ylabel(ylabel)
        ax.grid(color=LIGHT_GRAY, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize=8)

    fig.suptitle(f"{figure_title} ({mode})", fontsize=13, weight="bold", y=1.02)
    fig.tight_layout()
    save_figure(fig, stem)


def ag_random_cloud_centered_cosine_curves(mode: str = "mean_pool") -> dict[str, np.ndarray]:
    base = REPO_ROOT / f"out/pass_2026-04-29/external_agnews_random64_full_model_distance_{mode}"
    grid = np.linspace(0.0, 1.0, 101)
    per_split: dict[str, list[np.ndarray]] = {"within-label": [], "all pairs": [], "between-label": []}

    for distance_path in sorted(base.glob("*_distance_512/layerwise_pair_distances_long.csv")):
        manifest_path = distance_path.parent / "pair_manifest.csv"
        categories: dict[str, tuple[str, str]] = {}
        for row in read_csv_rows(manifest_path):
            if row["pair_group"] == "ag_news_random_64_stratified":
                categories[row["pair_id"]] = (row["category_a"], row["category_b"])

        by_layer: dict[int, dict[str, list[float]]] = defaultdict(lambda: {"within-label": [], "all pairs": [], "between-label": []})
        with distance_path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if row["pair_group"] != "ag_news_random_64_stratified":
                    continue
                if row["metric"] != "centered_cosine":
                    continue
                layer = int(row["layer_index"])
                value = float(row["distance"])
                category_a, category_b = categories[row["pair_id"]]
                by_layer[layer]["all pairs"].append(value)
                if category_a == category_b:
                    by_layer[layer]["within-label"].append(value)
                else:
                    by_layer[layer]["between-label"].append(value)

        final_layer = max(by_layer)
        for split_name in per_split:
            points = [
                (layer, mean(values[split_name]))
                for layer, values in sorted(by_layer.items())
                if values[split_name]
            ]
            per_split[split_name].append(normalized_curve(points, grid))

    return {split: np.vstack(curves).mean(axis=0) for split, curves in per_split.items()}


def generate_centered_cosine_comparisons(mode: str = "mean_pool", stem: str = "appendix_centered_cosine_comparisons") -> None:
    grid = np.linspace(0.0, 1.0, 101)
    family_groups = [group for _, a, b, _, _ in TASK_PAIRS for group in (a, b)]
    curves = aggregate_summary_curves(mode, "centered_cosine", family_groups)
    ag_split_curves = ag_random_cloud_centered_cosine_curves(mode)

    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.4))
    axes = axes.ravel()
    for ax, (title, related_group, control_group, related_label, control_label) in zip(axes, TASK_PAIRS):
        ax.plot(grid, curves[related_group], color=COLORS["related"], linewidth=2.1, label=related_label)
        ax.plot(grid, curves[control_group], color=COLORS["control"], linewidth=2.1, linestyle="--", label=control_label)
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
        ax.set_xlabel("normalized layer depth")
        ax.set_ylabel("centered-cosine distance")
        ax.grid(color=LIGHT_GRAY, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize=8)

    ax = axes[4]
    ax.plot(grid, ag_split_curves["within-label"], color=COLORS["green"], linewidth=2.1, label="within-label")
    ax.plot(grid, ag_split_curves["all pairs"], color=COLORS["all"], linewidth=2.1, label="all pairs")
    ax.plot(grid, ag_split_curves["between-label"], color=COLORS["red"], linewidth=2.1, label="between-label")
    ax.set_title("AG News random cloud", loc="left", fontsize=11, weight="bold")
    ax.set_xlabel("normalized layer depth")
    ax.set_ylabel("centered-cosine distance")
    ax.grid(color=LIGHT_GRAY, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8)

    axes[5].axis("off")
    axes[5].text(
        0.02,
        0.82,
        f"Curves aggregate four checkpoints\nunder {mode} extraction.\n\n"
        "Related/same conditions should stay\nbelow controlled alternatives\nwhen centered cosine captures structure.",
        fontsize=10,
        va="top",
    )

    fig.suptitle(f"Centered-cosine comparisons across controlled prompt families ({mode})", fontsize=13, weight="bold", y=1.02)
    fig.tight_layout()
    save_figure(fig, stem)


def generate_centering_robustness_probe() -> None:
    """Plot the four-model centering-scope robustness probe."""

    path = (
        REPO_ROOT
        / "out/pass_2026-05-08/contrast_centered_cosine_full_4model/"
        / "contrast_centered_cosine_final_layer_gaps.csv"
    )
    rows = read_csv_rows(path)
    contrast_order = [
        "stsb_low_minus_high",
        "ag_cross_minus_same",
        "mind_random_minus_same",
        "simlex_random_minus_correlated",
    ]
    center_order = ["family_center", "contrast_center", "suite_center"]
    model_order = MODEL_ORDER

    gaps_by_center: dict[tuple[str, str], list[float]] = defaultdict(list)
    gaps_by_model: dict[tuple[str, str], float] = {}
    for row in rows:
        contrast = row["contrast_id"]
        center_scope = row["center_scope"]
        model = row["model_slug"]
        gap = float(row["gap_control_minus_related"])
        gaps_by_center[(contrast, center_scope)].append(gap)
        if center_scope == "contrast_center":
            gaps_by_model[(contrast, model)] = gap

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("white")

    ax = axes[0]
    x = np.arange(len(contrast_order))
    width = 0.23
    for offset, center_scope, color in zip(
        [-width, 0.0, width],
        center_order,
        [COLORS["related"], COLORS["control"], COLORS["all"]],
    ):
        values = [
            mean(gaps_by_center[(contrast, center_scope)])
            for contrast in contrast_order
        ]
        ax.bar(
            x + offset,
            values,
            width,
            label=CONTRAST_CENTER_LABELS[center_scope],
            color=color,
        )
    ax.axhline(0, color="#222222", linewidth=0.9)
    ax.set_xticks(x, [CONTRAST_LABELS[contrast] for contrast in contrast_order])
    ax.set_ylabel("final-layer control minus related gap")
    ax.set_title("A. Average across four checkpoints", loc="left", fontsize=11, weight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper right")

    ax = axes[1]
    y = np.arange(len(contrast_order))
    height = 0.18
    offsets = np.linspace(-1.5 * height, 1.5 * height, len(model_order))
    model_colors = {
        "gpt2": COLORS["green"],
        "phi4mini": COLORS["control"],
        "mistral7b": COLORS["related"],
        "gemma3_12b": COLORS["red"],
    }
    for offset, model in zip(offsets, model_order):
        values = [gaps_by_model[(contrast, model)] for contrast in contrast_order]
        ax.barh(y + offset, values, height, color=model_colors[model], label=MODEL_LABELS[model])
    ax.axvline(0, color="#222222", linewidth=0.9)
    ax.set_yticks(y, [CONTRAST_LABELS[contrast].replace("\n", " ") for contrast in contrast_order])
    ax.invert_yaxis()
    ax.set_xlabel("contrast-centered gap")
    ax.set_title("B. Contrast center by model", loc="left", fontsize=11, weight="bold")
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    for axis in axes:
        axis.grid(axis="y" if axis is axes[0] else "x", color=LIGHT_GRAY, linewidth=0.7)
        axis.set_axisbelow(True)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    fig.suptitle("Centered-cosine gaps under alternative centering scopes", fontsize=13, weight="bold", y=1.03)
    fig.tight_layout()
    save_figure(fig, "appendix_centering_robustness_probe")


def generate_contrast_centered_cosine_comparisons() -> None:
    """Plot contrast-centered cosine distances for the full four-model suite."""

    path = (
        REPO_ROOT
        / "out/pass_2026-05-08/contrast_centered_cosine_full_4model/"
        / "contrast_centered_cosine_layerwise_summary.csv"
    )
    rows = [
        row
        for row in read_csv_rows(path)
        if row["center_scope"] == "contrast_center"
    ]
    grid = np.linspace(0.0, 1.0, 101)
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 7.2))
    axes = axes.ravel()

    for ax, (contrast_id, title, related_condition, control_condition, related_label, control_label) in zip(axes, CONTRASTS):
        condition_curves: dict[str, list[np.ndarray]] = defaultdict(list)
        models = sorted({row["model_slug"] for row in rows if row["contrast_id"] == contrast_id})
        for model in models:
            for condition in [related_condition, control_condition]:
                points = [
                    (int(row["layer_index"]), float(row["mean"]))
                    for row in rows
                    if row["contrast_id"] == contrast_id
                    and row["model_slug"] == model
                    and row["condition"] == condition
                ]
                if points:
                    condition_curves[condition].append(normalized_curve(points, grid))

        related_curve = np.vstack(condition_curves[related_condition]).mean(axis=0)
        control_curve = np.vstack(condition_curves[control_condition]).mean(axis=0)
        ax.plot(grid, related_curve, color=COLORS["related"], linewidth=2.1, label=related_label)
        ax.plot(grid, control_curve, color=COLORS["control"], linewidth=2.1, linestyle="--", label=control_label)
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
        ax.set_xlabel("normalized layer depth")
        ax.set_ylabel("contrast-centered cosine distance")
        ax.grid(color=LIGHT_GRAY, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize=8)

    fig.suptitle("Contrast-centered cosine comparisons across controlled prompt families", fontsize=13, weight="bold", y=1.02)
    fig.tight_layout()
    save_figure(fig, "appendix_centered_cosine_comparisons")


def main() -> None:
    generate_metric_sweep_all_families()
    generate_raw_l2_all_families()
    generate_norm_diagnostics()
    generate_raw_l2_task_comparisons()
    generate_task_comparisons(
        metric="raw_l2",
        mode="last_token",
        stem="appendix_raw_l2_task_comparisons_last_token",
        figure_title="Raw L2 semantic, topic, and lexical comparisons",
        ylabel="mean raw L2 distance",
    )
    generate_task_comparisons(
        metric="raw_cosine",
        mode="mean_pool",
        stem="appendix_raw_cosine_task_comparisons_mean_pool",
        figure_title="Raw cosine semantic, topic, and lexical comparisons",
        ylabel="mean raw cosine distance",
    )
    generate_task_comparisons(
        metric="raw_cosine",
        mode="last_token",
        stem="appendix_raw_cosine_task_comparisons_last_token",
        figure_title="Raw cosine semantic, topic, and lexical comparisons",
        ylabel="mean raw cosine distance",
    )
    generate_contrast_centered_cosine_comparisons()
    generate_centered_cosine_comparisons(
        mode="last_token",
        stem="appendix_centered_cosine_comparisons_last_token",
    )
    generate_centering_robustness_probe()
    print(f"Wrote appendix figures to {APPENDIX_FIGURE_DIR}")


if __name__ == "__main__":
    main()
