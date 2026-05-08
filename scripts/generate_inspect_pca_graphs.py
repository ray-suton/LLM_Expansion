#!/usr/bin/env python3
"""Generate PCA layer snapshots for the active inspect graph pack."""

from __future__ import annotations

import argparse
import gc
import json
import shutil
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

from distance_extraction.config import DistanceRunConfig
from distance_extraction.hidden_states import EncodedPromptSet, HiddenStateExtractor
from distance_extraction.prompts import PromptRecord, load_prompt_records, subsample_prompt_records
from scripts.generate_inspect_graphs import FAMILY_COLORS, FAMILY_LABELS, FAMILY_ORDER
from scripts.run_distance_extraction_pass import MODEL_SPECS, ModelSpec

SIZE_MODEL_DEFAULTS = {
    "small": "gpt2",
    "mid": "phi4mini",
    "big": "gemma3_12b",
}

POINT_TRANSFORM_DESCRIPTIONS = {
    "raw": "raw hidden-state vectors",
    "centered": "layer-centered hidden-state vectors",
    "centered_unit": "layer-centered, row-normalized vectors matching centered-cosine geometry",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", default="prompt_suites/external_prompt_suite_stsb_agnews_words_512.jsonl")
    parser.add_argument("--out_dir", default="insepct_graphs/pca_layers")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--extraction_mode", choices=("mean_pool", "last_token"), default="mean_pool")
    parser.add_argument("--max_prompts", type=int, default=None)
    parser.add_argument("--models", nargs="+", default=list(SIZE_MODEL_DEFAULTS.values()))
    parser.add_argument(
        "--point_transform",
        choices=tuple(POINT_TRANSFORM_DESCRIPTIONS),
        default="centered_unit",
    )
    parser.add_argument(
        "--pca_scope",
        choices=("per_layer", "shared_layers"),
        default="per_layer",
        help="per_layer makes each layer panel locally readable; shared_layers uses one PCA plane per model.",
    )
    return parser.parse_args()


def model_specs_by_slug() -> dict[str, ModelSpec]:
    return {spec.slug: spec for spec in MODEL_SPECS}


def model_size_label(slug: str) -> str:
    for size, default_slug in SIZE_MODEL_DEFAULTS.items():
        if slug == default_slug:
            return size
    return "selected"


def selected_layers(encoded: EncodedPromptSet) -> list[int]:
    embedding_layers = [info.layer_index for info in encoded.layer_infos if info.layer_type == "embedding"]
    transformer_layers = [info.layer_index for info in encoded.layer_infos if info.layer_type == "transformer"]
    if not transformer_layers:
        return [info.layer_index for info in encoded.layer_infos]

    layers = []
    if embedding_layers:
        layers.append(embedding_layers[0])
    layers.extend(
        [
            transformer_layers[0],
            transformer_layers[(len(transformer_layers) - 1) // 2],
            transformer_layers[-1],
        ]
    )
    return list(dict.fromkeys(layers))


def layer_type_lookup(encoded: EncodedPromptSet) -> dict[int, str]:
    return {info.layer_index: info.layer_type for info in encoded.layer_infos}


def layer_position_lookup(encoded: EncodedPromptSet) -> dict[int, int]:
    return {info.layer_index: idx for idx, info in enumerate(encoded.layer_infos)}


def layer_label(layer_id: int, layer_type: str) -> str:
    if layer_type == "embedding":
        return f"Layer {layer_id}\nembedding"
    return f"Layer {layer_id}"


def family_for_record(record: PromptRecord) -> str:
    return str(record.metadata.get("pair_group", "unknown"))


def transform_matrix(matrix: np.ndarray, point_transform: str) -> np.ndarray:
    transformed = matrix.astype(np.float32, copy=False)
    if point_transform == "raw":
        return transformed
    centered = transformed - transformed.mean(axis=0, keepdims=True)
    if point_transform == "centered":
        return centered.astype(np.float32, copy=False)
    if point_transform == "centered_unit":
        norms = np.linalg.norm(centered, axis=1, keepdims=True)
        return (centered / np.where(norms > 1e-12, norms, 1.0)).astype(np.float32, copy=False)
    raise ValueError(f"Unsupported point transform: {point_transform}")


def fit_shared_pca(matrices: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    combined = np.vstack(matrices).astype(np.float32, copy=False)
    center = combined.mean(axis=0)
    centered = combined - center
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    components = np.zeros((2, centered.shape[1]), dtype=np.float32)
    available = min(2, vt.shape[0])
    components[:available] = vt[:available]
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


def project_layerwise(matrices: list[np.ndarray]) -> tuple[list[np.ndarray], list[tuple[float, float]]]:
    projected_layers = []
    explained_layers = []
    for matrix in matrices:
        center, components, explained = fit_shared_pca([matrix])
        projected_layers.append(project(matrix, center, components))
        explained_layers.append(explained)
    return projected_layers, explained_layers


def axis_limits(projected_layers: list[np.ndarray]) -> tuple[tuple[float, float], tuple[float, float]]:
    combined = np.vstack(projected_layers)
    x_min, y_min = combined.min(axis=0)
    x_max, y_max = combined.max(axis=0)
    x_pad = max((x_max - x_min) * 0.08, 1e-3)
    y_pad = max((y_max - y_min) * 0.08, 1e-3)
    return (float(x_min - x_pad), float(x_max + x_pad)), (float(y_min - y_pad), float(y_max + y_pad))


def draw_layer(
    ax: plt.Axes,
    coordinates: np.ndarray,
    families: list[str],
    ordered_families: list[str],
) -> None:
    for family in ordered_families:
        indices = [idx for idx, value in enumerate(families) if value == family]
        if not indices:
            continue
        points = coordinates[indices]
        ax.scatter(
            points[:, 0],
            points[:, 1],
            s=18,
            alpha=0.72,
            linewidths=0,
            color=FAMILY_COLORS.get(family, "#666666"),
            label=FAMILY_LABELS.get(family, family),
        )
    ax.axhline(0, color="#dddddd", linewidth=0.7)
    ax.axvline(0, color="#dddddd", linewidth=0.7)
    ax.grid(alpha=0.14)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#bbbbbb")
    ax.spines["bottom"].set_color("#bbbbbb")


def ordered_family_names(families: list[str]) -> list[str]:
    ordered = [family for family in FAMILY_ORDER if family in set(families)]
    ordered.extend(sorted(set(families) - set(ordered)))
    return ordered


def project_matrices(
    matrices: list[np.ndarray],
    pca_scope: str,
) -> tuple[list[np.ndarray], list[tuple[float, float]], tuple[float, float], tuple[tuple[float, float], tuple[float, float]] | None, str]:
    if pca_scope == "shared_layers":
        center, components, explained = fit_shared_pca(matrices)
        projected_layers = [project(matrix, center, components) for matrix in matrices]
        explained_layers = [explained for _ in matrices]
        return projected_layers, explained_layers, explained, axis_limits(projected_layers), "shared PCA across selected layers"

    projected_layers, explained_layers = project_layerwise(matrices)
    explained = tuple(float(np.mean([item[idx] for item in explained_layers])) for idx in range(2))
    return projected_layers, explained_layers, explained, None, "per-layer PCA"


def plot_pca_snapshot(
    *,
    spec: ModelSpec,
    output_path: Path,
    title_subject: str,
    encoded: EncodedPromptSet,
    layer_ids: list[int],
    layer_types: dict[int, str],
    matrices: list[np.ndarray],
    families: list[str],
    ordered_families: list[str],
    pca_scope: str,
    point_transform: str,
) -> dict[str, object]:
    projected_layers, explained_layers, explained, shared_limits, scope_label = project_matrices(matrices, pca_scope)

    fig, axes = plt.subplots(1, len(layer_ids), figsize=(4.3 * len(layer_ids), 4.8), squeeze=False)
    for ax, layer_id, coordinates in zip(axes[0], layer_ids, projected_layers, strict=True):
        draw_layer(ax, coordinates, families, ordered_families)
        layer_explained = explained_layers[list(layer_ids).index(layer_id)]
        ax.set_title(
            f"{layer_label(layer_id, layer_types[layer_id])}\n"
            f"PC1+PC2={layer_explained[0]:.1%}+{layer_explained[1]:.1%}",
            fontsize=10,
        )
        xlim, ylim = shared_limits if shared_limits is not None else axis_limits([coordinates])
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8)
    size = model_size_label(spec.slug)
    fig.suptitle(
        f"{spec.slug} ({size}): {title_subject}, {scope_label}\n"
        f"{encoded.extraction_description}; {POINT_TRANSFORM_DESCRIPTIONS[point_transform]}; "
        f"mean PC1+PC2={explained[0]:.2%}+{explained[1]:.2%}",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0.17, 1, 0.88))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)

    return {
        "model": spec.model,
        "slug": spec.slug,
        "size": size,
        "extraction_mode": encoded.extraction_mode,
        "extraction_description": encoded.extraction_description,
        "layers": ",".join(str(layer_id) for layer_id in layer_ids),
        "layer_types": ",".join(layer_types[layer_id] for layer_id in layer_ids),
        "point_count": len(encoded.records),
        "families": ",".join(ordered_families),
        "pca_scope": pca_scope,
        "point_transform": point_transform,
        "point_transform_description": POINT_TRANSFORM_DESCRIPTIONS[point_transform],
        "pca_explained_pc1": explained[0],
        "pca_explained_pc2": explained[1],
        "pca_explained_by_layer": json.dumps(
            {
                str(layer_id): [layer_explained[0], layer_explained[1]]
                for layer_id, layer_explained in zip(layer_ids, explained_layers, strict=True)
            },
            sort_keys=True,
        ),
        "figure": str(output_path),
    }


def plot_model_pca(
    *,
    encoded: EncodedPromptSet,
    spec: ModelSpec,
    out_dir: Path,
    pca_scope: str,
    point_transform: str,
) -> list[dict[str, object]]:
    layer_ids = selected_layers(encoded)
    layer_positions = layer_position_lookup(encoded)
    layer_types = layer_type_lookup(encoded)
    layer_suffix = "-".join(str(layer_id) for layer_id in layer_ids)
    families_all = [family_for_record(record) for record in encoded.records]
    ordered_families = ordered_family_names(families_all)
    model_dir = out_dir / spec.slug
    matrices_all = [
        transform_matrix(encoded.layer_states[layer_positions[layer_id]], point_transform)
        for layer_id in layer_ids
    ]

    rows: list[dict[str, object]] = []
    all_figure = model_dir / (
        f"all_families_layers_{layer_suffix}_{encoded.extraction_mode}_{point_transform}_{pca_scope}_pca.png"
    )
    all_row = plot_pca_snapshot(
        spec=spec,
        output_path=all_figure,
        title_subject="all prompt families",
        encoded=encoded,
        layer_ids=layer_ids,
        layer_types=layer_types,
        matrices=matrices_all,
        families=families_all,
        ordered_families=ordered_families,
        pca_scope=pca_scope,
        point_transform=point_transform,
    )
    all_row.update({"view": "all_families", "family": "all_families"})
    rows.append(all_row)

    for family in ordered_families:
        indices = [idx for idx, value in enumerate(families_all) if value == family]
        if len(indices) < 2:
            continue
        matrices = [matrix[indices] for matrix in matrices_all]
        family_label = FAMILY_LABELS.get(family, family)
        family_figure = model_dir / "families" / (
            f"{family}_layers_{layer_suffix}_{encoded.extraction_mode}_{point_transform}_{pca_scope}_pca.png"
        )
        row = plot_pca_snapshot(
            spec=spec,
            output_path=family_figure,
            title_subject=f"{family_label} family",
            encoded=encoded,
            layer_ids=layer_ids,
            layer_types=layer_types,
            matrices=matrices,
            families=[family] * len(indices),
            ordered_families=[family],
            pca_scope=pca_scope,
            point_transform=point_transform,
        )
        row.update({"view": "family", "family": family, "point_count": len(indices), "families": family})
        rows.append(row)

    write_model_readme(rows, model_dir, spec.slug)
    return rows


def extract_and_plot(spec: ModelSpec, records: list[PromptRecord], args: argparse.Namespace, out_dir: Path) -> list[dict[str, object]]:
    config = DistanceRunConfig(
        model=spec.model,
        prompts=Path(args.prompts),
        out_dir=out_dir / spec.slug,
        device=args.device,
        max_length=args.max_length,
        batch_size=spec.batch_size,
        seed=args.seed,
        extraction_mode=args.extraction_mode,
        trust_remote_code=spec.trust_remote_code,
        max_prompts=args.max_prompts,
    )
    encoded = HiddenStateExtractor(config).extract(records)
    try:
        return plot_model_pca(
            encoded=encoded,
            spec=spec,
            out_dir=out_dir,
            pca_scope=args.pca_scope,
            point_transform=args.point_transform,
        )
    finally:
        del encoded
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def write_readme(
    rows: list[dict[str, object]],
    out_dir: Path,
    prompts: str,
    pca_scope: str,
    point_transform: str,
) -> None:
    scope_note = (
        "Each layer panel uses its own PCA plane so family structure inside that layer is readable."
        if pca_scope == "per_layer"
        else "Each PNG uses one shared PCA plane per model fitted across the selected layers."
    )
    lines = [
        "# PCA Layer Snapshots",
        "",
        "Small/mid/big model PCA views for the current 512-prompt suite.",
        "",
        f"- Prompt suite: `{prompts}`",
        f"- {scope_note}",
        f"- Point transform: {POINT_TRANSFORM_DESCRIPTIONS[point_transform]}.",
        "- Selected layers are embedding layer `0`, early transformer, middle transformer, and final transformer.",
        "- Folders are organized by model. Each model folder contains one all-family overview and one PNG per prompt family.",
        "- Points are prompts; colors are prompt families in the overview and single-family points in family files.",
        "",
        "Generated model folders:",
        "",
    ]
    for slug in sorted({str(row["slug"]) for row in rows}):
        count = sum(1 for row in rows if str(row["slug"]) == slug)
        lines.append(f"- `{slug}/`: {count} PCA figures")
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_model_readme(rows: list[dict[str, object]], model_dir: Path, slug: str) -> None:
    lines = [
        f"# PCA Layer Snapshots: {slug}",
        "",
        "Files:",
        "",
    ]
    for row in rows:
        figure = Path(str(row["figure"]))
        lines.append(
            f"- `{figure.relative_to(model_dir)}`: `{row['view']}` / `{row['family']}`, layers `{row['layers']}`"
        )
    (model_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    specs = model_specs_by_slug()
    selected_specs = [specs[slug] for slug in args.models if slug in specs]
    missing = [slug for slug in args.models if slug not in specs]
    if missing:
        raise ValueError(f"Unknown model slugs: {missing}")

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = subsample_prompt_records(load_prompt_records(args.prompts), args.max_prompts, args.seed)

    rows: list[dict[str, object]] = []
    for spec in selected_specs:
        print(f"=== PCA {spec.model} ({spec.slug}) ===", flush=True)
        rows.extend(extract_and_plot(spec, records, args, out_dir))

    frame = pd.DataFrame(rows)
    manifest_csv = out_dir / "pca_layer_manifest.csv"
    manifest_json = out_dir / "pca_layer_manifest.json"
    frame.to_csv(manifest_csv, index=False)
    manifest_json.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    write_readme(rows, out_dir, args.prompts, args.pca_scope, args.point_transform)
    print(f"Wrote {len(rows)} PCA figures to {out_dir}")
    print(f"Wrote {manifest_csv}")
    print(f"Wrote {manifest_json}")


if __name__ == "__main__":
    main()
