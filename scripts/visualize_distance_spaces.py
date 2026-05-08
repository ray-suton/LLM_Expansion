#!/usr/bin/env python3
"""Visualize selected hidden-state spaces for every target model and prompt family."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from distance_extraction.config import DEFAULT_EXTRACTION_MODE, EXTRACTION_MODE_DESCRIPTIONS, DistanceRunConfig
from distance_extraction.hidden_states import EncodedPromptSet, HiddenStateExtractor
from distance_extraction.pairs import build_pair_manifests
from distance_extraction.prompts import PromptRecord, load_prompt_records, subsample_prompt_records
from run_distance_extraction_pass import MODEL_SPECS

DEFAULT_OUT_ROOT = Path("out/pass_2026-04-26")
DEFAULT_VIZ_DIR = DEFAULT_OUT_ROOT / "space_visualizations"
DEFAULT_PROMPTS = "prompt_suites/synthetic_prompt_suite_320.jsonl"
SYNTHETIC_PAIR_GROUP_ORDER = [
    "sentence_100w_random",
    "sentence_100w_correlated",
    "sentence_meaningful_noncorrelated",
    "sentence_meaningful_correlated",
    "word_random",
    "word_correlated",
]
POINT_TRANSFORM_LABELS = {
    "raw": "raw hidden-state points",
    "centered": "centroid-subtracted hidden-state points",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", default=DEFAULT_PROMPTS)
    parser.add_argument("--out_root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--viz_dir", default=str(DEFAULT_VIZ_DIR))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--extraction_mode",
        choices=("mean_pool", "last_token"),
        default=DEFAULT_EXTRACTION_MODE,
    )
    parser.add_argument("--max_prompts", type=int, default=None)
    parser.add_argument("--models", nargs="+", default=None, help="Optional model slugs to visualize.")
    parser.add_argument(
        "--layer_ids",
        default=None,
        help=(
            "Optional comma-separated exact layer indices to visualize, e.g. "
            "0,1,6,8,10,11,12 for GPT-2 with embedding plus denser late layers."
        ),
    )
    parser.add_argument(
        "--include_embedding_layer",
        action="store_true",
        help="Prepend layer 0 embedding output to the selected early/mid/final transformer layers.",
    )
    parser.add_argument(
        "--pca_scope",
        choices=("shared_layers", "per_layer"),
        default="shared_layers",
        help=(
            "shared_layers fits one PCA plane over the selected layers; "
            "per_layer fits an independent PCA plane for each selected layer."
        ),
    )
    parser.add_argument(
        "--point_transform",
        choices=tuple(POINT_TRANSFORM_LABELS),
        default="raw",
        help=(
            "raw projects hidden-state vectors with ordinary mean-centered PCA; "
            "centered subtracts the layer centroid over all analyzed prompts before projection."
        ),
    )
    return parser.parse_args()


def parse_layer_ids(layer_ids: str | None) -> list[int] | None:
    if layer_ids is None:
        return None
    parsed = [int(part.strip()) for part in layer_ids.split(",") if part.strip()]
    if not parsed:
        raise ValueError("--layer_ids must contain at least one integer layer index")
    return list(dict.fromkeys(parsed))


def selected_visualization_layers(
    encoded: EncodedPromptSet,
    include_embedding_layer: bool,
    requested_layer_ids: list[int] | None,
) -> list[int]:
    available_layers = {info.layer_index for info in encoded.layer_infos}
    if requested_layer_ids is not None:
        missing = [layer_id for layer_id in requested_layer_ids if layer_id not in available_layers]
        if missing:
            raise ValueError(f"Requested layer ids are not available for this model: {missing}")
        return requested_layer_ids

    layers = [info.layer_index for info in encoded.layer_infos if info.layer_type == "transformer"]
    if not layers:
        selected = [info.layer_index for info in encoded.layer_infos]
    else:
        middle = layers[(len(layers) - 1) // 2]
        selected = [layers[0], middle, layers[-1]]
    if include_embedding_layer:
        embedding_layers = [info.layer_index for info in encoded.layer_infos if info.layer_type == "embedding"]
        selected = embedding_layers[:1] + selected
    return list(dict.fromkeys(selected))


def layer_type_lookup(encoded: EncodedPromptSet) -> dict[int, str]:
    return {info.layer_index: info.layer_type for info in encoded.layer_infos}


def layer_label(layer_id: int, layer_type: str) -> str:
    if layer_type == "embedding":
        return f"Layer {layer_id}\nembedding"
    return f"Layer {layer_id}"


def layer_policy_label(layer_ids: list[int], include_embedding_layer: bool, requested_layer_ids: list[int] | None) -> str:
    if requested_layer_ids is not None:
        return "explicit layers " + ",".join(str(layer_id) for layer_id in layer_ids)
    if include_embedding_layer:
        return "embedding plus early/mid/final transformer layers"
    return "early/mid/final transformer layers; embedding layer excluded"


def layer_lookup(encoded: EncodedPromptSet) -> dict[int, int]:
    return {info.layer_index: idx for idx, info in enumerate(encoded.layer_infos)}


def records_by_pair_group(records: list[PromptRecord]) -> dict[str, list[int]]:
    grouped: dict[str, list[int]] = {}
    for record in records:
        pair_group = str(record.metadata.get("pair_group", ""))
        grouped.setdefault(pair_group, []).append(record.sample_idx)
    return {group: indices for group, indices in grouped.items() if indices}


def pair_group_order(grouped: dict[str, list[int]]) -> list[str]:
    known = [group for group in SYNTHETIC_PAIR_GROUP_ORDER if group in grouped]
    discovered = [group for group in grouped if group not in SYNTHETIC_PAIR_GROUP_ORDER]
    return known + discovered


def transform_points(matrix: np.ndarray, point_transform: str) -> np.ndarray:
    transformed = matrix.astype(np.float32, copy=False)
    if point_transform == "raw":
        return transformed
    if point_transform == "centered":
        return transformed - transformed.mean(axis=0, keepdims=True)
    raise ValueError(f"Unsupported point transform: {point_transform}")


def point_transform_suffix(point_transform: str) -> str:
    return "" if point_transform == "raw" else f"_{point_transform}"


def extraction_mode_suffix(extraction_mode: str) -> str:
    return f"_{extraction_mode}"


def fit_projector(
    matrices: list[np.ndarray],
    *,
    center_projection: bool,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    combined = np.vstack(matrices).astype(np.float32, copy=False)
    if center_projection:
        center = combined.mean(axis=0)
    else:
        center = np.zeros(combined.shape[1], dtype=np.float32)
    centered = combined - center
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    components = np.zeros((2, centered.shape[1]), dtype=np.float32)
    available_components = min(2, vt.shape[0])
    components[:available_components] = vt[:available_components]
    variances = singular_values**2
    total = float(variances.sum())
    if total <= 0:
        explained = (0.0, 0.0)
    else:
        explained = (
            float(variances[0] / total) if len(variances) > 0 else 0.0,
            float(variances[1] / total) if len(variances) > 1 else 0.0,
        )
    return center, components, explained


def project(matrix: np.ndarray, center: np.ndarray, components: np.ndarray) -> np.ndarray:
    return (matrix.astype(np.float32, copy=False) - center) @ components.T


def project_layers(
    *,
    matrices: list[np.ndarray],
    layer_ids: list[int],
    pca_scope: str,
    center_projection: bool,
) -> tuple[list[np.ndarray], tuple[float, float], dict[str, list[float]]]:
    if pca_scope == "shared_layers":
        center, components, explained = fit_projector(matrices, center_projection=center_projection)
        projected_layers = [project(matrix, center, components) for matrix in matrices]
        return projected_layers, explained, {"shared_layers": [explained[0], explained[1]]}

    projected_layers = []
    explained_by_layer: dict[str, list[float]] = {}
    for layer_id, matrix in zip(layer_ids, matrices, strict=True):
        center, components, explained = fit_projector([matrix], center_projection=center_projection)
        projected_layers.append(project(matrix, center, components))
        explained_by_layer[str(layer_id)] = [explained[0], explained[1]]

    explained_values = np.asarray(list(explained_by_layer.values()), dtype=np.float32)
    mean_explained = tuple(float(value) for value in explained_values.mean(axis=0))
    return projected_layers, mean_explained, explained_by_layer


def axis_limits(projected_layers: list[np.ndarray]) -> tuple[tuple[float, float], tuple[float, float]]:
    combined = np.vstack(projected_layers)
    x_min, y_min = combined.min(axis=0)
    x_max, y_max = combined.max(axis=0)
    x_pad = max((x_max - x_min) * 0.08, 1e-3)
    y_pad = max((y_max - y_min) * 0.08, 1e-3)
    return (float(x_min - x_pad), float(x_max + x_pad)), (float(y_min - y_pad), float(y_max + y_pad))


def draw_family_layer(
    ax: plt.Axes,
    coordinates: np.ndarray,
    global_indices: list[int],
    pair_rows: pd.DataFrame,
) -> None:
    local_index = {sample_idx: local_idx for local_idx, sample_idx in enumerate(global_indices)}
    ax.scatter(coordinates[:, 0], coordinates[:, 1], s=16, color="#4d4d4d", alpha=0.30, linewidths=0)
    colors = plt.get_cmap("tab20").colors

    for pair_rank, row in enumerate(pair_rows.itertuples(index=False)):
        left = local_index.get(int(row.sample_idx_a))
        right = local_index.get(int(row.sample_idx_b))
        if left is None or right is None:
            continue
        color = colors[pair_rank % len(colors)]
        segment = coordinates[[left, right]]
        ax.plot(segment[:, 0], segment[:, 1], color=color, alpha=0.72, linewidth=0.9)
        ax.scatter(segment[:, 0], segment[:, 1], s=20, color=[color], alpha=0.90, linewidths=0)


def plot_family_figure(
    *,
    output_path: Path,
    model_slug: str,
    pair_group: str,
    layer_ids: list[int],
    layer_labels: list[str],
    projected_layers: list[np.ndarray],
    global_indices: list[int],
    pair_rows: pd.DataFrame,
    explained: tuple[float, float],
    explained_by_layer: dict[str, list[float]],
    pca_scope: str,
    point_transform: str,
    extraction_description: str,
) -> None:
    fig, axes = plt.subplots(1, len(layer_ids), figsize=(4.2 * len(layer_ids), 4.0), squeeze=False)
    shared_limits = axis_limits(projected_layers) if pca_scope == "shared_layers" else None
    for ax, layer_id, label, coordinates in zip(axes[0], layer_ids, layer_labels, projected_layers, strict=True):
        draw_family_layer(ax, coordinates, global_indices, pair_rows)
        if pca_scope == "shared_layers":
            xlim, ylim = shared_limits
            ax.set_title(label)
        else:
            xlim, ylim = axis_limits([coordinates])
            layer_explained = explained_by_layer[str(layer_id)]
            ax.set_title(
                f"{label}\n"
                f"PC1+PC2={layer_explained[0]:.2%}+{layer_explained[1]:.2%}"
            )
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.grid(alpha=0.18)
    if pca_scope == "shared_layers":
        subtitle = (
            "shared PCA over selected layers, explained variance PC1+PC2="
            f"{explained[0]:.2%}+{explained[1]:.2%}"
        )
    else:
        subtitle = "per-layer PCA; axes are local to each layer"
    fig.suptitle(
        f"{model_slug} / {pair_group}\n"
        f"{extraction_description}; {POINT_TRANSFORM_LABELS[point_transform]}; {subtitle}",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_model_grid(
    *,
    output_path: Path,
    model_slug: str,
    rows: list[dict[str, object]],
    pca_scope: str,
    layer_policy: str,
    point_transform: str,
    extraction_description: str,
) -> None:
    if not rows:
        return
    layer_ids = rows[0]["layer_ids"]
    layer_labels = rows[0]["layer_labels"]
    fig, axes = plt.subplots(
        len(rows),
        len(layer_ids),
        figsize=(4.0 * len(layer_ids), 3.2 * len(rows)),
        squeeze=False,
    )

    for row_idx, row in enumerate(rows):
        projected_layers = row["projected_layers"]
        shared_limits = axis_limits(projected_layers) if pca_scope == "shared_layers" else None
        for col_idx, (layer_id, label) in enumerate(zip(layer_ids, layer_labels, strict=True)):
            ax = axes[row_idx, col_idx]
            coordinates = projected_layers[col_idx]
            draw_family_layer(
                ax,
                coordinates,
                row["global_indices"],
                row["pair_rows"],
            )
            if row_idx == 0:
                ax.set_title(label)
            if col_idx == 0:
                ax.set_ylabel(str(row["pair_group"]))
            else:
                ax.set_ylabel("")
            xlim, ylim = shared_limits if pca_scope == "shared_layers" else axis_limits([coordinates])
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(alpha=0.14)
    scope_label = "shared PCA" if pca_scope == "shared_layers" else "per-layer PCA"
    fig.suptitle(
        f"{model_slug}: {extraction_description}; {POINT_TRANSFORM_LABELS[point_transform]} "
        f"at {layer_policy} ({scope_label})",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def build_model_visualizations(
    *,
    spec,
    records: list[PromptRecord],
    args: argparse.Namespace,
    viz_dir: Path,
) -> list[dict[str, object]]:
    config = DistanceRunConfig(
        model=spec.model,
        prompts=Path(args.prompts),
        out_dir=viz_dir / spec.slug,
        device=args.device,
        max_length=args.max_length,
        batch_size=spec.batch_size,
        seed=args.seed,
        extraction_mode=args.extraction_mode,
        trust_remote_code=spec.trust_remote_code,
        max_prompts=args.max_prompts,
    )
    encoded = HiddenStateExtractor(config).extract(records)
    pair_manifest = build_pair_manifests(encoded.records, config.seed).tracked
    layer_map = layer_lookup(encoded)
    layer_types = layer_type_lookup(encoded)
    requested_layer_ids = parse_layer_ids(args.layer_ids)
    layer_ids = selected_visualization_layers(encoded, args.include_embedding_layer, requested_layer_ids)
    layer_labels = [layer_label(layer_id, layer_types[layer_id]) for layer_id in layer_ids]
    layer_policy = layer_policy_label(layer_ids, args.include_embedding_layer, requested_layer_ids)
    grouped = records_by_pair_group(encoded.records)

    metadata_rows: list[dict[str, object]] = []
    grid_rows: list[dict[str, object]] = []
    model_dir = viz_dir / spec.slug

    for pair_group in pair_group_order(grouped):
        global_indices = grouped.get(pair_group, [])
        if not global_indices:
            continue
        matrices = [
            transform_points(encoded.layer_states[layer_map[layer_id]][global_indices], args.point_transform)
            for layer_id in layer_ids
        ]
        projected_layers, explained, explained_by_layer = project_layers(
            matrices=matrices,
            layer_ids=layer_ids,
            pca_scope=args.pca_scope,
            center_projection=args.point_transform == "raw",
        )
        pair_rows = pair_manifest[pair_manifest["pair_group"] == pair_group].copy()
        transform_suffix = point_transform_suffix(args.point_transform)
        mode_suffix = extraction_mode_suffix(args.extraction_mode)
        pca_suffix = (
            f"{transform_suffix}_pca.png"
            if args.pca_scope == "shared_layers"
            else f"{transform_suffix}_per_layer_pca.png"
        )
        filename = f"{pair_group}_layers_{'-'.join(str(layer) for layer in layer_ids)}{mode_suffix}{pca_suffix}"
        output_path = model_dir / filename
        plot_family_figure(
            output_path=output_path,
            model_slug=spec.slug,
            pair_group=pair_group,
            layer_ids=layer_ids,
            layer_labels=layer_labels,
            projected_layers=projected_layers,
            global_indices=global_indices,
            pair_rows=pair_rows,
            explained=explained,
            explained_by_layer=explained_by_layer,
            pca_scope=args.pca_scope,
            point_transform=args.point_transform,
            extraction_description=encoded.extraction_description,
        )
        metadata_rows.append(
            {
                "model": spec.model,
                "slug": spec.slug,
                "pair_group": pair_group,
                "layers": ",".join(str(layer) for layer in layer_ids),
                "layer_types": ",".join(layer_types[layer] for layer in layer_ids),
                "layer_policy": layer_policy,
                "point_count": len(global_indices),
                "tracked_pair_count": len(pair_rows),
                "pca_explained_pc1": explained[0],
                "pca_explained_pc2": explained[1],
                "pca_scope": args.pca_scope,
                "pca_explained_by_layer": json.dumps(explained_by_layer, sort_keys=True),
                "point_transform": args.point_transform,
                "point_transform_description": POINT_TRANSFORM_LABELS[args.point_transform],
                "extraction_mode": encoded.extraction_mode,
                "extraction_description": encoded.extraction_description,
                "figure": str(output_path),
            }
        )
        grid_rows.append(
            {
                "pair_group": pair_group,
                "layer_ids": layer_ids,
                "layer_labels": layer_labels,
                "projected_layers": projected_layers,
                "global_indices": global_indices,
                "pair_rows": pair_rows,
                "explained_by_layer": explained_by_layer,
            }
        )

    grid_suffix = ".png" if args.pca_scope == "shared_layers" else "_per_layer.png"
    grid_suffix = f"{extraction_mode_suffix(args.extraction_mode)}{point_transform_suffix(args.point_transform)}{grid_suffix}"
    plot_model_grid(
        output_path=model_dir / f"{spec.slug}_family_space_grid_layers_{'-'.join(str(layer) for layer in layer_ids)}{grid_suffix}",
        model_slug=spec.slug,
        rows=grid_rows,
        pca_scope=args.pca_scope,
        layer_policy=layer_policy,
        point_transform=args.point_transform,
        extraction_description=EXTRACTION_MODE_DESCRIPTIONS[args.extraction_mode],
    )

    del encoded
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return metadata_rows


def main() -> None:
    args = parse_args()
    requested_layer_ids = parse_layer_ids(args.layer_ids)
    selected_slugs = set(args.models or [spec.slug for spec in MODEL_SPECS])
    viz_dir = Path(args.viz_dir)
    viz_dir.mkdir(parents=True, exist_ok=True)

    records = subsample_prompt_records(load_prompt_records(args.prompts), args.max_prompts, args.seed)
    all_rows: list[dict[str, object]] = []
    run_rows: list[dict[str, object]] = []
    for spec in MODEL_SPECS:
        if spec.slug not in selected_slugs:
            continue
        print(f"=== Visualizing {spec.model} ({spec.slug}) ===", flush=True)
        model_rows = build_model_visualizations(spec=spec, records=records, args=args, viz_dir=viz_dir)
        all_rows.extend(model_rows)
        run_rows.append({"spec": asdict(spec), "family_figures": len(model_rows)})

    metadata = pd.DataFrame(all_rows)
    metadata_path = viz_dir / "space_visualization_manifest.csv"
    metadata.to_csv(metadata_path, index=False)

    summary_path = viz_dir / "space_visualization_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "prompts": args.prompts,
                "device": args.device,
                "max_length": args.max_length,
                "seed": args.seed,
                "layer_policy": (
                    "explicit layers " + ",".join(str(layer_id) for layer_id in requested_layer_ids)
                    if requested_layer_ids is not None
                    else layer_policy_label([], args.include_embedding_layer, None)
                ),
                "layer_ids": requested_layer_ids,
                "include_embedding_layer": args.include_embedding_layer,
                "pca_scope": args.pca_scope,
                "point_transform": args.point_transform,
                "point_transform_description": POINT_TRANSFORM_LABELS[args.point_transform],
                "extraction_mode": args.extraction_mode,
                "extraction_description": EXTRACTION_MODE_DESCRIPTIONS[args.extraction_mode],
                "models": run_rows,
                "manifest": str(metadata_path),
            },
            handle,
            indent=2,
        )
    print(f"Wrote {metadata_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
