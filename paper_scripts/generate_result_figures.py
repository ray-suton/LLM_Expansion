#!/usr/bin/env python3
"""Generate paper-ready result figures from local experiment artifacts."""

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
FIGURE_DIR = PAPER_DIR / "figures"

MODEL_LABELS = {
    "gpt2": "GPT-2",
    "phi4mini": "Phi-4-mini",
    "mistral7b": "Mistral-7B",
    "gemma3_12b": "Gemma-3-12B",
}
MODEL_ORDER = ["gpt2", "phi4mini", "mistral7b", "gemma3_12b"]

BLUE = "#2F6F9F"
ORANGE = "#D98C3A"
GREEN = "#3F7F5F"
RED = "#B65454"
GRAY = "#5E6772"
LIGHT_GRAY = "#D8DEE6"

CONTRAST_CENTER_PATH = (
    REPO_ROOT
    / "out/pass_2026-05-08/contrast_centered_cosine_full_4model"
)

CONTRASTS = [
    ("stsb_low_minus_high", "STS-B low - high", "high", "low"),
    ("ag_cross_minus_same", "AG cross - same", "same", "cross"),
    ("mind_random_minus_same", "MIND random - same", "same", "random"),
    ("simlex_random_minus_correlated", "SimLex random - corr.", "correlated", "random"),
]


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def save_figure(fig: plt.Figure, stem: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def normalized_curve(points: list[tuple[int, float]], grid: np.ndarray) -> np.ndarray:
    points = sorted(points)
    x = np.array([layer for layer, _ in points], dtype=float)
    y = np.array([value for _, value in points], dtype=float)
    x = x / x.max() if x.max() > 0 else x
    return np.interp(grid, x, y)


def parse_mind_brief(mode: str = "mean_pool") -> dict[str, dict[str, float]]:
    """Parse the paper-facing MIND raw/centered L2 summary table."""

    brief = (
        REPO_ROOT
        / "out/pass_2026-05-05/mind_random_vs_same_existing_summary/"
        / "mind_random_vs_same_brief.md"
    )
    text = brief.read_text()
    section = text.split(f"## {mode}", 1)[1]
    section = section.split("\n## ", 1)[0]
    values: dict[str, dict[str, float]] = {}

    for line in section.splitlines():
        if not line.startswith("| `mind_news_"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        pair_group = cells[0].strip("`")
        values[pair_group] = {
            "raw_l2_layer0": float(cells[1]),
            "raw_l2_final": float(cells[2]),
            "raw_l2_ratio": float(cells[3]),
            "centered_normalized_l2_layer0": float(cells[4]),
            "centered_normalized_l2_final": float(cells[5]),
        }
    return values


def load_norm_gap_values() -> dict[str, tuple[float, float]]:
    path = (
        REPO_ROOT
        / "out/pass_2026-05-05/mind_meaningful_vs_unigram_random_all_models/"
        / "combined/all_model_norm_growth_random_minus_meaningful.csv"
    )
    rows = read_csv_rows(path)
    values: dict[str, tuple[float, float]] = {}
    for row in rows:
        values[row["model_slug"]] = (
            float(row["raw_norm_mean_final_random_minus_meaningful"]),
            float(row["family_centered_norm_mean_final_random_minus_meaningful"]),
        )
    return values


def generate_main_figure_1() -> None:
    norm_gaps = load_norm_gap_values()
    mind = parse_mind_brief("mean_pool")

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.patch.set_facecolor("white")

    ax = axes[0]
    y = np.arange(len(MODEL_ORDER))
    raw = [norm_gaps[slug][0] for slug in MODEL_ORDER]
    centered = [norm_gaps[slug][1] for slug in MODEL_ORDER]
    height = 0.34

    ax.barh(y - height / 2, raw, height, label="raw norm gap", color=BLUE)
    ax.barh(y + height / 2, centered, height, label="family-centered radius gap", color=ORANGE)
    ax.axvline(0, color="#222222", linewidth=0.9)
    ax.set_yticks(y, [MODEL_LABELS[slug] for slug in MODEL_ORDER])
    ax.invert_yaxis()
    ax.set_xlabel("final-layer unigram-random minus meaningful")
    ax.set_title("A. Raw magnitude and centered radius disagree", loc="left", fontsize=11, weight="bold")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.grid(axis="x", color=LIGHT_GRAY, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.text(
        0.02,
        0.98,
        "raw norm: + in 4/4 models\ncentered radius: - in 4/4 models",
        transform=ax.transAxes,
        fontsize=8,
        color="#30363d",
        va="top",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.86, "pad": 3},
    )

    ax = axes[1]
    labels = ["layer 0", "final"]
    x = np.arange(len(labels))
    same = [
        mind["mind_news_same_category"]["raw_l2_layer0"],
        mind["mind_news_same_category"]["raw_l2_final"],
    ]
    random = [
        mind["mind_news_random_64_category"]["raw_l2_layer0"],
        mind["mind_news_random_64_category"]["raw_l2_final"],
    ]
    ax.plot(x, same, marker="o", color=GREEN, linewidth=2.2, label="MIND same-category")
    ax.plot(x, random, marker="o", color=RED, linewidth=2.2, label="MIND random-category")
    ax.set_xticks(x, labels)
    ax.set_ylabel("mean raw L2 distance")
    ax.set_title("B. Raw L2 expands for both pair surfaces", loc="left", fontsize=11, weight="bold")
    ax.grid(axis="y", color=LIGHT_GRAY, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.annotate("17.18x", xy=(1, same[1]), xytext=(0.72, same[1] + 7), fontsize=8, color=GREEN)
    ax.annotate("18.35x", xy=(1, random[1]), xytext=(0.72, random[1] + 7), fontsize=8, color=RED)
    ax.set_ylim(0, max(random[1], same[1]) * 1.22)

    for axis in axes:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    fig.suptitle("Broad expansion is not semantic evidence by itself", y=1.03, fontsize=13, weight="bold")
    fig.tight_layout()
    save_figure(fig, "main_fig1_broad_expansion")


def final_family_means(mode: str) -> dict[str, dict[str, float]]:
    base = REPO_ROOT / f"out/pass_2026-04-29/external_agnews_random64_full_model_distance_{mode}"
    by_model: dict[str, dict[str, float]] = {}

    for path in sorted(base.glob("*_distance_512/layerwise_family_distance_summary.csv")):
        model = path.parent.name.replace("_distance_512", "")
        centered_rows = [row for row in read_csv_rows(path) if row["metric"] == "centered_cosine"]
        final_layer = max(int(row["layer_index"]) for row in centered_rows)
        by_model[model] = {
            row["pair_group"]: float(row["mean"])
            for row in centered_rows
            if int(row["layer_index"]) == final_layer
        }
    return by_model


def centered_cosine_task_gaps() -> dict[str, dict[str, float]]:
    contrasts = [
        ("STS-B low - high", "stsb_low_similarity", "stsb_high_similarity"),
        ("AG cross - same", "ag_news_cross_topic", "ag_news_same_topic"),
        ("MIND random - same", "mind_news_random_64_category", "mind_news_same_category"),
        ("SimLex random - correlated", "word_random", "word_correlated"),
    ]
    output: dict[str, dict[str, float]] = {}

    for mode in ["mean_pool", "last_token"]:
        families = final_family_means(mode)
        mode_values: dict[str, float] = {}
        for label, control_group, related_group in contrasts:
            gaps = [
                row[control_group] - row[related_group]
                for row in families.values()
                if control_group in row and related_group in row
            ]
            mode_values[label] = mean(gaps)
        output[mode] = mode_values
    return output


def ag_random_cloud_split(mode: str) -> dict[str, float]:
    base = REPO_ROOT / f"out/pass_2026-04-29/external_agnews_random64_full_model_distance_{mode}"
    per_model: dict[str, list[float]] = defaultdict(list)

    for distance_path in sorted(base.glob("*_distance_512/layerwise_pair_distances_long.csv")):
        manifest_path = distance_path.parent / "pair_manifest.csv"
        category_by_pair: dict[str, tuple[str, str]] = {}
        for row in read_csv_rows(manifest_path):
            if row["pair_group"] == "ag_news_random_64_stratified":
                category_by_pair[row["pair_id"]] = (row["category_a"], row["category_b"])

        selected_rows: list[dict[str, str]] = []
        final_layer = -1
        with distance_path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if row["pair_group"] != "ag_news_random_64_stratified":
                    continue
                if row["metric"] != "centered_cosine":
                    continue
                layer = int(row["layer_index"])
                if layer > final_layer:
                    final_layer = layer
                    selected_rows = [row]
                elif layer == final_layer:
                    selected_rows.append(row)

        within: list[float] = []
        between: list[float] = []
        all_pairs: list[float] = []
        for row in selected_rows:
            value = float(row["distance"])
            all_pairs.append(value)
            category_a, category_b = category_by_pair[row["pair_id"]]
            if category_a == category_b:
                within.append(value)
            else:
                between.append(value)

        per_model["within-label"].append(mean(within))
        per_model["all pairs"].append(mean(all_pairs))
        per_model["between-label"].append(mean(between))

    return {key: mean(values) for key, values in per_model.items()}


def ag_random_cloud_layer_trace(mode: str = "mean_pool", model_slug: str = "gpt2") -> dict[str, list[tuple[int, float]]]:
    base = REPO_ROOT / f"out/pass_2026-04-29/external_agnews_random64_full_model_distance_{mode}"
    distance_path = base / f"{model_slug}_distance_512/layerwise_pair_distances_long.csv"
    manifest_path = base / f"{model_slug}_distance_512/pair_manifest.csv"

    category_by_pair: dict[str, tuple[str, str]] = {}
    for row in read_csv_rows(manifest_path):
        if row["pair_group"] == "ag_news_random_64_stratified":
            category_by_pair[row["pair_id"]] = (row["category_a"], row["category_b"])

    by_layer: dict[int, dict[str, list[float]]] = defaultdict(
        lambda: {"within-label": [], "all pairs": [], "between-label": []}
    )
    with distance_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["pair_group"] != "ag_news_random_64_stratified":
                continue
            if row["metric"] != "centered_cosine":
                continue
            layer = int(row["layer_index"])
            value = float(row["distance"])
            category_a, category_b = category_by_pair[row["pair_id"]]
            by_layer[layer]["all pairs"].append(value)
            if category_a == category_b:
                by_layer[layer]["within-label"].append(value)
            else:
                by_layer[layer]["between-label"].append(value)

    return {
        split_name: [
            (layer, mean(split_values[split_name]))
            for layer, split_values in sorted(by_layer.items())
            if split_values[split_name]
        ]
        for split_name in ["within-label", "all pairs", "between-label"]
    }


def contrast_centered_gap_curves() -> dict[str, np.ndarray]:
    path = CONTRAST_CENTER_PATH / "contrast_centered_cosine_layerwise_summary.csv"
    rows = [
        row
        for row in read_csv_rows(path)
        if row["center_scope"] == "contrast_center"
    ]
    grid = np.linspace(0.0, 1.0, 101)
    curves: dict[str, list[np.ndarray]] = defaultdict(list)

    for contrast_id, _label, related_condition, control_condition in CONTRASTS:
        models = sorted({row["model_slug"] for row in rows if row["contrast_id"] == contrast_id})
        for model in models:
            by_layer: dict[int, dict[str, float]] = defaultdict(dict)
            for row in rows:
                if row["contrast_id"] != contrast_id or row["model_slug"] != model:
                    continue
                by_layer[int(row["layer_index"])][row["condition"]] = float(row["mean"])
            points = [
                (layer, values[control_condition] - values[related_condition])
                for layer, values in sorted(by_layer.items())
                if related_condition in values and control_condition in values
            ]
            if points:
                curves[contrast_id].append(normalized_curve(points, grid))

    return {
        contrast_id: np.vstack(model_curves).mean(axis=0)
        for contrast_id, model_curves in curves.items()
        if model_curves
    }


def contrast_centered_final_gaps() -> dict[str, dict[str, float]]:
    path = CONTRAST_CENTER_PATH / "contrast_centered_cosine_final_layer_gaps.csv"
    rows = [
        row
        for row in read_csv_rows(path)
        if row["center_scope"] == "contrast_center"
    ]
    output: dict[str, dict[str, float]] = {}
    for contrast_id, label, _related, _control in CONTRASTS:
        values = {
            row["model_slug"]: float(row["gap_control_minus_related"])
            for row in rows
            if row["contrast_id"] == contrast_id
        }
        output[label] = {model: values[model] for model in MODEL_ORDER if model in values}
        output[label]["mean"] = mean(values.values())
    return output


def centering_scope_final_gaps() -> dict[str, dict[str, float]]:
    path = CONTRAST_CENTER_PATH / "contrast_centered_cosine_final_layer_gaps.csv"
    rows = read_csv_rows(path)
    output: dict[str, dict[str, float]] = {}
    for contrast_id, label, _related, _control in CONTRASTS:
        output[label] = {}
        for center_scope in ["family_center", "contrast_center", "suite_center"]:
            values = [
                float(row["gap_control_minus_related"])
                for row in rows
                if row["contrast_id"] == contrast_id
                and row["center_scope"] == center_scope
            ]
            output[label][center_scope] = mean(values)
    return output


def generate_main_figure_2() -> None:
    final_gaps = contrast_centered_final_gaps()
    scope_gaps = centering_scope_final_gaps()

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.25), gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.patch.set_facecolor("white")

    ax = axes[0]
    labels = list(final_gaps.keys())
    y = np.arange(len(labels))
    plotted_models = [model for model in MODEL_ORDER if model in next(iter(final_gaps.values()))]
    height = 0.18
    offsets = np.linspace(-1.5 * height, 1.5 * height, len(plotted_models))
    model_colors = {
        "gpt2": GREEN,
        "phi4mini": ORANGE,
        "mistral7b": BLUE,
        "gemma3_12b": RED,
    }
    for offset, model in zip(offsets, plotted_models):
        gaps = [final_gaps[label][model] for label in labels]
        ax.barh(y + offset, gaps, height, color=model_colors[model], label=MODEL_LABELS[model])
    ax.axvline(0, color="#222222", linewidth=0.9)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("final contrast-centered gap")
    ax.set_title("A. Final contrast-centered gap by model", loc="left", fontsize=11, weight="bold")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(axis="x", color=LIGHT_GRAY, linewidth=0.7)
    ax.set_axisbelow(True)

    ax = axes[1]
    x = np.arange(len(labels))
    width = 0.23
    short_labels = ["STS-B\nlow - high", "AG News\ncross - same", "MIND\nrandom - same", "SimLex\nrandom - corr."]
    for offset, center_scope, color, label in [
        (-width, "family_center", BLUE, "family center"),
        (0.0, "contrast_center", ORANGE, "contrast center"),
        (width, "suite_center", GRAY, "suite center"),
    ]:
        values = [scope_gaps[gap_label][center_scope] for gap_label in labels]
        ax.bar(x + offset, values, width, color=color, label=label)
    ax.axhline(0, color="#222222", linewidth=0.9)
    ax.set_xticks(x, short_labels)
    ax.set_ylabel("average final gap")
    ax.set_title("B. Centering-scope comparison", loc="left", fontsize=11, weight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.grid(axis="y", color=LIGHT_GRAY, linewidth=0.7)
    ax.set_axisbelow(True)

    for axis in axes:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    fig.suptitle("Contrast-centered cosine recovers sentence, topic, and category structure", y=1.03, fontsize=13, weight="bold")
    fig.tight_layout()
    save_figure(fig, "main_fig2_centered_cosine_results")


def main() -> None:
    generate_main_figure_1()
    generate_main_figure_2()
    print(f"Wrote result figures to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
