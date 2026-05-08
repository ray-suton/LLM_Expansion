#!/usr/bin/env python3
"""Generate inspect graphs for centered-cosine prompt-family trajectories."""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODEL_ORDER = [
    ("gpt2", "GPT-2"),
    ("phi4mini", "Phi-4-mini"),
    ("mistral7b", "Mistral-7B"),
    ("gemma3_12b", "Gemma-3-12B"),
]

FAMILY_ORDER = [
    "stsb_high_similarity",
    "stsb_low_similarity",
    "ag_news_same_topic",
    "ag_news_cross_topic",
    "ag_news_random_64_stratified",
    "word_correlated",
    "word_random",
    "mind_news_same_category",
    "mind_news_random_64_category",
]

FAMILY_LABELS = {
    "stsb_high_similarity": "STS-B high",
    "stsb_low_similarity": "STS-B low",
    "ag_news_same_topic": "AG same",
    "ag_news_cross_topic": "AG cross",
    "ag_news_random_64_stratified": "AG random 64",
    "word_correlated": "Word corr",
    "word_random": "Word random",
    "mind_news_same_category": "MIND same article",
    "mind_news_random_64_category": "MIND random article",
}

FAMILY_COLORS = {
    "stsb_high_similarity": "#26735d",
    "stsb_low_similarity": "#6baed6",
    "ag_news_same_topic": "#d98b2b",
    "ag_news_cross_topic": "#8c564b",
    "ag_news_random_64_stratified": "#e377c2",
    "word_correlated": "#7b5fb2",
    "word_random": "#999999",
    "mind_news_same_category": "#1f77b4",
    "mind_news_random_64_category": "#d62728",
}

AG_RANDOM_MEAN_NOTE = (
    "AG random all = arithmetic mean over C(64,2)=2016 unordered pairs per layer; "
    "within label = 480 pairs; between label = 1536 pairs."
)

CONTRASTS = [
    ("STS high vs low", "stsb_low_similarity", "stsb_high_similarity"),
    ("AG same vs cross", "ag_news_cross_topic", "ag_news_same_topic"),
    ("AG same vs random 64", "ag_news_random_64_stratified", "ag_news_same_topic"),
    ("AG cross vs random 64", "ag_news_random_64_stratified", "ag_news_cross_topic"),
    ("MIND same vs random article", "mind_news_random_64_category", "mind_news_same_category"),
    ("Word corr vs random", "word_random", "word_correlated"),
]

PAIRWISE_COMPARISONS = [
    {
        "slug": "stsb_high_vs_low",
        "title": "STS-B high vs low",
        "families": ["stsb_high_similarity", "stsb_low_similarity"],
        "interpretation": "baseline sentence similarity control",
    },
    {
        "slug": "ag_same_vs_cross",
        "title": "AG News same topic vs cross topic",
        "families": ["ag_news_same_topic", "ag_news_cross_topic"],
        "interpretation": "baseline article topic control",
    },
    {
        "slug": "ag_main_groups_random64",
        "title": "AG News same/cross topic vs random cloud",
        "families": ["ag_news_same_topic", "ag_news_cross_topic", "ag_news_random_64_stratified"],
        "interpretation": "main AG News 64-prompt families plus the 64-prompt random all-pairs cloud",
    },
    {
        "slug": "word_correlated_vs_random",
        "title": "Word correlated vs random",
        "families": ["word_correlated", "word_random"],
        "interpretation": "baseline lexical similarity control",
    },
    {
        "slug": "mind_same_vs_random_article",
        "title": "MIND same article vs random article",
        "families": ["mind_news_same_category", "mind_news_random_64_category"],
        "interpretation": "experiment article coherence vs cross-subcategory null",
    },
]


@dataclass(frozen=True)
class LoadedFrame:
    mode: str
    frame: pd.DataFrame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out_dir", default="insepct_graphs")
    parser.add_argument("--run_root", default="out/pass_2026-04-28")
    parser.add_argument("--distance_prefix", default="external_agnews_random64_full_model_distance")
    return parser.parse_args()


def distance_root(run_root: Path, mode: str, distance_prefix: str) -> Path:
    return run_root / f"{distance_prefix}_{mode}"


def load_mode(run_root: Path, mode: str, distance_prefix: str) -> LoadedFrame:
    rows: list[pd.DataFrame] = []
    root = distance_root(run_root, mode, distance_prefix)
    for slug, model_name in MODEL_ORDER:
        model_dir = root / f"{slug}_distance_512"
        path = model_dir / "layerwise_family_distance_summary.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path)
        frame = frame[frame["metric"] == "centered_cosine"].copy()
        frame["model_slug"] = slug
        frame["model_name"] = model_name
        frame["mode"] = mode
        rows.append(frame)
    return LoadedFrame(mode=mode, frame=pd.concat(rows, ignore_index=True))


def final_layer_rows(frame: pd.DataFrame) -> pd.DataFrame:
    selected = []
    for _, model_frame in frame.groupby(["mode", "model_slug"], sort=False):
        max_layer = model_frame["layer_index"].max()
        selected.append(model_frame[model_frame["layer_index"] == max_layer])
    return pd.concat(selected, ignore_index=True)


def style_axis(ax: plt.Axes) -> None:
    ax.grid(True, axis="y", color="#dddddd", linewidth=0.7)
    ax.grid(True, axis="x", color="#eeeeee", linewidth=0.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#bbbbbb")
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors="#333333", labelsize=8)


def display_mode(mode: str) -> str:
    return mode.replace("_", "-")


def clean_graph_dir(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in out_dir.iterdir():
        if item.is_dir() and item.name in {"mean_pool", "last_token", "mean-pool", "last-token"}:
            shutil.rmtree(item)
        elif item.is_file() and item.suffix.lower() in {".png", ".json", ".md"}:
            item.unlink()


def plot_pairwise_comparison(
    frame: pd.DataFrame,
    mode: str,
    model_slug: str,
    model_name: str,
    comparison: dict[str, object],
    out_dir: Path,
) -> Path:
    families = list(comparison["families"])
    sub = frame[frame["model_slug"] == model_slug]
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    values: list[float] = []

    for family in families:
        fam = sub[sub["pair_group"] == family].sort_values("layer_index")
        if fam.empty:
            raise ValueError(f"Missing family {family} for {mode}/{model_slug}")
        values.extend(fam["mean"].tolist())
        ax.plot(
            fam["layer_index"],
            fam["mean"],
            marker="o",
            linewidth=2.2,
            markersize=4,
            color=FAMILY_COLORS[family],
            label=FAMILY_LABELS[family],
        )

    low = min(values)
    high = max(values)
    pad = max((high - low) * 0.18, 0.015)
    ax.set_ylim(max(0.0, low - pad), high + pad)
    ax.set_title(f"{model_name} {display_mode(mode)}: {comparison['title']}", fontsize=12, pad=10)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Mean centered-cosine distance")
    ax.legend(frameon=False, fontsize=9)
    style_axis(ax)
    fig.tight_layout()

    mode_dir = out_dir / display_mode(mode)
    model_dir = mode_dir / model_slug
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / f"{comparison['slug']}.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_pairwise_graphs(frame: pd.DataFrame, mode: str, out_dir: Path) -> list[Path]:
    paths: list[Path] = []
    for model_slug, model_name in MODEL_ORDER:
        for comparison in PAIRWISE_COMPARISONS:
            paths.append(plot_pairwise_comparison(frame, mode, model_slug, model_name, comparison, out_dir))
    return paths


def ag_random_split_by_layer(model_dir: Path) -> pd.DataFrame:
    long = pd.read_csv(model_dir / "layerwise_pair_distances_long.csv")
    manifest = pd.read_csv(model_dir / "pair_manifest.csv")
    random_rows = long[
        (long["pair_group"] == "ag_news_random_64_stratified")
        & (long["metric"] == "centered_cosine")
        & (long["pair_scope"] == "all_family_pairs")
    ].merge(manifest[["pair_id", "category_a", "category_b"]], on="pair_id", how="left")
    random_rows["split"] = np.where(
        random_rows["category_a"] == random_rows["category_b"],
        "AG random within label",
        "AG random between label",
    )
    return (
        random_rows.groupby(["layer_index", "split"], as_index=False)
        .agg(mean=("distance", "mean"), pair_count=("distance", "size"))
    )


def label_with_pair_count(label: str, pair_count: int | None) -> str:
    if pair_count is None:
        return label
    return f"{label} ({pair_count} pairs)"


def plot_ag_random_split_graphs(
    frame: pd.DataFrame,
    mode: str,
    run_root: Path,
    distance_prefix: str,
    out_dir: Path,
) -> list[Path]:
    paths: list[Path] = []
    line_specs = [
        ("ag_news_random_64_stratified", "AG random all", "#e377c2", "-"),
    ]
    split_specs = [
        ("AG random within label", "#2ca02c", "--"),
        ("AG random between label", "#9467bd", "--"),
    ]
    root = distance_root(run_root, mode, distance_prefix)
    for model_slug, model_name in MODEL_ORDER:
        model_dir = root / f"{model_slug}_distance_512"
        split = ag_random_split_by_layer(model_dir)
        sub = frame[frame["model_slug"] == model_slug]
        fig, (ax, gap_ax) = plt.subplots(
            2,
            1,
            figsize=(8.4, 6.4),
            sharex=True,
            gridspec_kw={"height_ratios": [3.0, 1.3]},
        )
        values: list[float] = []
        baseline = None
        for family, label, color, linestyle in line_specs:
            fam = sub[sub["pair_group"] == family].sort_values("layer_index")
            values.extend(fam["mean"].tolist())
            pair_count = int(fam["pair_count"].iloc[0]) if not fam.empty else None
            baseline = fam[["layer_index", "mean"]].rename(columns={"mean": "baseline"})
            ax.plot(
                fam["layer_index"],
                fam["mean"],
                marker="o",
                linewidth=2.0,
                markersize=4,
                color=color,
                linestyle=linestyle,
                label=label_with_pair_count(label, pair_count),
            )
        if baseline is None or baseline.empty:
            raise ValueError(f"Missing AG random all-pairs baseline for {mode}/{model_slug}")
        for label, color, linestyle in split_specs:
            group = split[split["split"] == label].sort_values("layer_index")
            values.extend(group["mean"].tolist())
            pair_count = int(group["pair_count"].iloc[0]) if not group.empty else None
            ax.plot(
                group["layer_index"],
                group["mean"],
                marker="o",
                linewidth=2.0,
                markersize=4,
                color=color,
                linestyle=linestyle,
                label=label_with_pair_count(label, pair_count),
            )
            gap = pd.merge(
                group[["layer_index", "mean"]],
                baseline,
                on="layer_index",
                how="inner",
            ).sort_values("layer_index")
            gap["delta"] = gap["mean"] - gap["baseline"]
            gap_ax.plot(
                gap["layer_index"],
                gap["delta"],
                marker="o",
                linewidth=1.9,
                markersize=3.5,
                color=color,
                linestyle=linestyle,
                label=label.replace("AG random ", "") + " - all",
            )
        low = min(values)
        high = max(values)
        pad = max((high - low) * 0.18, 0.015)
        ax.set_ylim(max(0.0, low - pad), high + pad)
        ax.set_title(f"{model_name} {display_mode(mode)}: AG News random-cloud internal split", fontsize=12, pad=10)
        ax.set_ylabel("Mean centered-cosine distance")
        ax.legend(frameon=False, fontsize=8)
        style_axis(ax)
        gap_ax.axhline(0, color="#555555", linewidth=0.8)
        gap_ax.set_xlabel("Layer")
        gap_ax.set_ylabel("Gap vs all")
        gap_ax.legend(frameon=False, fontsize=8, loc="best")
        style_axis(gap_ax)
        fig.text(0.5, 0.018, AG_RANDOM_MEAN_NOTE, ha="center", fontsize=7, color="#444444")
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        model_out = out_dir / display_mode(mode) / model_slug
        model_out.mkdir(parents=True, exist_ok=True)
        path = model_out / "ag_random64_within_between.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        paths.append(path)
    return paths


def plot_trajectories_by_model(frame: pd.DataFrame, mode: str, out_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(17, 9), sharey=True)
    axes_flat = axes.flatten()
    for ax, (slug, model_name) in zip(axes_flat, MODEL_ORDER, strict=False):
        sub = frame[frame["model_slug"] == slug]
        for family in FAMILY_ORDER:
            fam = sub[sub["pair_group"] == family].sort_values("layer_index")
            ax.plot(
                fam["layer_index"],
                fam["mean"],
                marker="o",
                linewidth=1.7,
                markersize=3,
                color=FAMILY_COLORS[family],
                label=FAMILY_LABELS[family],
            )
        ax.set_title(model_name, fontsize=11, pad=8)
        ax.set_xlabel("Layer")
        style_axis(ax)
    axes_flat[0].set_ylabel("Centered cosine distance")
    axes_flat[3].set_ylabel("Centered cosine distance")
    axes_flat[-1].axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=8)
    fig.suptitle(f"{mode}: centered-cosine trajectories by prompt family", fontsize=15)
    fig.tight_layout(rect=(0, 0, 0.86, 0.95))
    path = out_dir / f"{mode}_family_trajectories_by_model.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_trajectories_by_family(frame: pd.DataFrame, mode: str, out_dir: Path) -> Path:
    fig, axes = plt.subplots(3, 3, figsize=(17, 12), sharey=False)
    for ax, family in zip(axes.flatten(), FAMILY_ORDER, strict=True):
        sub = frame[frame["pair_group"] == family]
        for slug, model_name in MODEL_ORDER:
            model_frame = sub[sub["model_slug"] == slug].sort_values("layer_index")
            ax.plot(
                model_frame["layer_index"],
                model_frame["mean"],
                marker="o",
                linewidth=1.7,
                markersize=3,
                label=model_name,
            )
        ax.set_title(FAMILY_LABELS[family], fontsize=11, pad=8)
        ax.set_xlabel("Layer")
        ax.set_ylabel("Centered cosine")
        style_axis(ax)
    handles, labels = axes.flatten()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle(f"{mode}: centered-cosine trajectories by model", fontsize=15)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    path = out_dir / f"{mode}_model_trajectories_by_family.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def matrix_for_heatmap(frame: pd.DataFrame) -> pd.DataFrame:
    final = final_layer_rows(frame)
    table = final.pivot_table(
        index="pair_group",
        columns="model_name",
        values="mean",
        aggfunc="first",
    )
    table = table.reindex(FAMILY_ORDER)
    return table[[name for _, name in MODEL_ORDER]]


def plot_heatmap(table: pd.DataFrame, title: str, path: Path, *, center: float | None = None) -> Path:
    values = table.to_numpy(dtype=float)
    fig_height = max(5.0, 0.52 * len(table) + 1.8)
    fig, ax = plt.subplots(figsize=(10.8, fig_height))
    if center is None:
        image = ax.imshow(values, aspect="auto", cmap="viridis")
    else:
        limit = np.nanmax(np.abs(values - center))
        image = ax.imshow(values, aspect="auto", cmap="coolwarm", vmin=center - limit, vmax=center + limit)
    ax.set_xticks(np.arange(len(table.columns)))
    ax.set_xticklabels(table.columns, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(table.index)))
    ax.set_yticklabels([FAMILY_LABELS.get(item, item) for item in table.index])
    ax.set_title(title, fontsize=14, pad=12)
    for row_idx in range(values.shape[0]):
        for col_idx in range(values.shape[1]):
            text_color = "white" if center is None and values[row_idx, col_idx] > np.nanmean(values) else "#111111"
            ax.text(col_idx, row_idx, f"{values[row_idx, col_idx]:.3f}", ha="center", va="center", fontsize=8, color=text_color)
    fig.colorbar(image, ax=ax, shrink=0.82, label="Centered cosine")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_contrasts(frame: pd.DataFrame, mode: str, out_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(17, 9), sharey=False)
    axes_flat = axes.flatten()
    for ax, (slug, model_name) in zip(axes_flat, MODEL_ORDER, strict=False):
        sub = frame[frame["model_slug"] == slug]
        for label, far_family, close_family in CONTRASTS:
            far = sub[sub["pair_group"] == far_family][["layer_index", "mean"]].rename(columns={"mean": "far"})
            close = sub[sub["pair_group"] == close_family][["layer_index", "mean"]].rename(columns={"mean": "close"})
            merged = pd.merge(far, close, on="layer_index", how="inner").sort_values("layer_index")
            merged["delta"] = merged["far"] - merged["close"]
            ax.plot(merged["layer_index"], merged["delta"], marker="o", linewidth=1.7, markersize=3, label=label)
        ax.axhline(0, color="#555555", linewidth=0.8)
        ax.set_title(model_name, fontsize=11, pad=8)
        ax.set_xlabel("Layer")
        ax.set_ylabel("Expected-direction gap")
        style_axis(ax)
    axes_flat[-1].axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=8)
    fig.suptitle(f"{mode}: centered-cosine contrast gaps over layers", fontsize=15)
    fig.tight_layout(rect=(0, 0, 0.84, 0.95))
    path = out_dir / f"{mode}_contrast_gaps_by_model.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_mind_focus(frame: pd.DataFrame, mode: str, out_dir: Path) -> Path:
    families = [
        "mind_news_same_category",
        "mind_news_random_64_category",
    ]
    fig, axes = plt.subplots(1, 5, figsize=(18, 4.4), sharey=True)
    for ax, (slug, model_name) in zip(axes, MODEL_ORDER, strict=True):
        sub = frame[frame["model_slug"] == slug]
        for family in families:
            fam = sub[sub["pair_group"] == family].sort_values("layer_index")
            ax.plot(
                fam["layer_index"],
                fam["mean"],
                marker="o",
                linewidth=2,
                markersize=4,
                color=FAMILY_COLORS[family],
                label=FAMILY_LABELS[family],
            )
        ax.set_title(model_name, fontsize=11)
        ax.set_xlabel("Layer")
        style_axis(ax)
    axes[0].set_ylabel("Centered cosine distance")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle(f"{mode}: MIND same article vs random article", fontsize=15)
    fig.tight_layout(rect=(0, 0.13, 1, 0.92))
    path = out_dir / f"{mode}_mind_family_focus.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def write_manifest(paths: list[Path], out_dir: Path, frames: list[LoadedFrame], run_root: Path, distance_prefix: str) -> None:
    pca_manifest_path = out_dir / "pca_layers" / "pca_layer_manifest.csv"
    pca_rows = pd.read_csv(pca_manifest_path).to_dict("records") if pca_manifest_path.exists() else []
    payload = {
        "description": "Pairwise raw family centered-cosine layer traces for the 512-prompt AG News random-cloud run.",
        "metric": "centered_cosine",
        "ag_news_random_cloud_mean": {
            "family": "ag_news_random_64_stratified",
            "all_pairs": 2016,
            "within_label_pairs": 480,
            "between_label_pairs": 1536,
            "calculation": "For each model, extraction mode, and layer, take the arithmetic mean of centered-cosine distances over all unordered pairs in the 64-prompt AG News stratified cloud.",
            "centering": "The centered-cosine distances are centered with the AG News random-cloud family centroid for this family.",
        },
        "source_roots": [str(distance_root(run_root, loaded.mode, distance_prefix)) for loaded in frames],
        "layout": "insepct_graphs/{mean-pool,last-token}/{model_slug}/{comparison}.png",
        "comparisons": [
            {
                "slug": item["slug"],
                "title": item["title"],
                "families": item["families"],
                "interpretation": item["interpretation"],
            }
            for item in PAIRWISE_COMPARISONS
        ]
        + [
            {
                "slug": "ag_random64_within_between",
                "title": "AG News random cloud within-label vs between-label split",
                "families": [
                    "ag_news_random_64_stratified",
                ],
                "interpretation": "dataset-native AG News background cloud split internally by label relation; compared only against its own all-pairs cloud baseline",
            }
        ],
        "graphs": [str(path.relative_to(out_dir)) for path in paths],
    }
    if pca_rows:
        payload["pca_layer_snapshots"] = [
            {
                "slug": row["slug"],
                "size": row["size"],
                "layers": row["layers"],
                "pca_scope": row["pca_scope"],
                "point_transform": row["point_transform"],
                "figure": str(Path(str(row["figure"])).relative_to(out_dir)),
            }
            for row in pca_rows
        ]
    (out_dir / "manifest.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    readme_lines = [
        "# Inspect Graphs",
        "",
        "Pairwise raw family behavior across layers for the 512-prompt AG News random-cloud run.",
        "",
        "AG News random-cloud mean calculation:",
        "",
        "- `AG random all`: arithmetic mean over all unordered pairs among the 64 stratified AG News prompts, so `C(64,2)=2016` centered-cosine distances per layer.",
        "- `AG random within label`: same pair manifest restricted to shared AG News labels, `480` pairs per layer.",
        "- `AG random between label`: same pair manifest restricted to different AG News labels, `1536` pairs per layer.",
        "- Centered cosine is computed after centering this family by the `ag_news_random_64_stratified` cloud centroid.",
        "- The random-cloud split plot compares the within-label and between-label subsets only against the random cloud's own all-pairs baseline. It intentionally does not overlay designed AG same/cross pairs, because those are centered by their own family centroids.",
        "",
        "Folder layout:",
        "",
        "- `mean-pool/<model>/...`: mean-pool extraction.",
        "- `last-token/<model>/...`: last-token extraction.",
        "",
        "Each model folder contains these raw centered-cosine family comparisons:",
        "",
    ]
    readme_lines.extend(
        f"- `{item['slug']}.png`: {', '.join(FAMILY_LABELS[family] for family in item['families'])}"
        for item in PAIRWISE_COMPARISONS
    )
    readme_lines.append(
        "- `ag_random64_within_between.png`: AG random all, AG random within label, AG random between label, plus gaps against AG random all"
    )
    readme_lines.extend(
        [
            "",
            "PCA layer snapshots:",
            "",
            "- `pca_layers/`: model-foldered PCA views with one all-family overview and one file per prompt family at embedding, early, middle, and late layers.",
            "",
        ]
    )
    if pca_rows:
        for slug in sorted({str(row["slug"]) for row in pca_rows}):
            model_rows = [row for row in pca_rows if str(row["slug"]) == slug]
            first = model_rows[0]
            readme_lines.append(
                f"- `pca_layers/{slug}/`: {len(model_rows)} figures, "
                f"{first['size']} model, layers `{first['layers']}`"
            )
        readme_lines.append("")
    readme_lines.extend(
        [
            "",
            "Generated files:",
            "",
        ]
    )
    readme_lines.extend(f"- `{path.relative_to(out_dir)}`" for path in paths)
    (out_dir / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    run_root = Path(args.run_root)
    out_dir = Path(args.out_dir)
    clean_graph_dir(out_dir)

    loaded = [
        load_mode(run_root, "mean_pool", args.distance_prefix),
        load_mode(run_root, "last_token", args.distance_prefix),
    ]
    graph_paths: list[Path] = []

    for item in loaded:
        graph_paths.extend(plot_pairwise_graphs(item.frame, item.mode, out_dir))
        graph_paths.extend(
            plot_ag_random_split_graphs(item.frame, item.mode, run_root, args.distance_prefix, out_dir)
        )

    write_manifest(graph_paths, out_dir, loaded, run_root, args.distance_prefix)
    print(f"Wrote {len(graph_paths)} graphs to {out_dir}")


if __name__ == "__main__":
    main()

"""
Legacy overview-graph entry point kept below as historical reference. The active
main above intentionally emits only pairwise raw family traces and no deltas.
"""


def legacy_write_manifest(paths: list[Path], out_dir: Path, frames: list[LoadedFrame], run_root: Path, distance_prefix: str) -> None:
    readme_lines = [
        "# Inspect Graphs",
        "",
    ]
    readme_lines.extend(f"- `{path.name}`" for path in paths)
    (out_dir / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")


def legacy_main() -> None:
    args = parse_args()
    run_root = Path(args.run_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    loaded = [
        load_mode(run_root, "mean_pool", args.distance_prefix),
        load_mode(run_root, "last_token", args.distance_prefix),
    ]
    graph_paths: list[Path] = []

    for item in loaded:
        frame = item.frame
        graph_paths.append(plot_trajectories_by_model(frame, item.mode, out_dir))
        graph_paths.append(plot_trajectories_by_family(frame, item.mode, out_dir))
        graph_paths.append(plot_contrasts(frame, item.mode, out_dir))
        graph_paths.append(plot_mind_focus(frame, item.mode, out_dir))
        graph_paths.append(plot_heatmap(matrix_for_heatmap(frame), f"{item.mode}: final-layer centered cosine", out_dir / f"{item.mode}_final_layer_heatmap.png"))

    mean_table = matrix_for_heatmap(loaded[0].frame)
    last_table = matrix_for_heatmap(loaded[1].frame)
    diff = last_table - mean_table
    graph_paths.append(plot_heatmap(diff, "last_token minus mean_pool: final-layer centered cosine", out_dir / "last_token_minus_mean_pool_final_layer_heatmap.png", center=0.0))

    legacy_write_manifest(graph_paths, out_dir, loaded, run_root, args.distance_prefix)
    print(f"Wrote {len(graph_paths)} graphs to {out_dir}")
