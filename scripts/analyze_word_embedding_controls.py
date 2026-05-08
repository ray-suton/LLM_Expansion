#!/usr/bin/env python3
"""Analyze word-only prompt controls with direct input-token embeddings."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from distance_extraction.config import PairScope
from distance_extraction.metrics import pair_distances, summarize_distances
from distance_extraction.pairs import build_pair_manifests
from distance_extraction.prompts import PromptRecord, load_prompt_records

WORD_GROUPS = {"word_random", "word_correlated"}
METRICS = ("raw_l2", "raw_cosine", "centered_l2", "centered_cosine")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="openai-community/gpt2")
    parser.add_argument("--prompts", default="prompt_suites/external_prompt_suite_stsb_agnews_words_320.jsonl")
    parser.add_argument("--out_dir", default="out/pass_2026-04-26/external_simlex_word_embedding_direct_gpt2")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trust_remote_code", action="store_true")
    return parser.parse_args()


def detect_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def word_records(records: list[PromptRecord]) -> list[PromptRecord]:
    selected = [record for record in records if str(record.metadata.get("pair_group")) in WORD_GROUPS]
    if not selected:
        raise ValueError("No word-only prompt records found")
    return [
        PromptRecord(sample_idx=idx, text=record.text, metadata=dict(record.metadata))
        for idx, record in enumerate(selected)
    ]


@torch.inference_mode()
def extract_mean_input_embeddings(
    records: list[PromptRecord],
    *,
    model_name: str,
    device: torch.device,
    trust_remote_code: bool,
) -> tuple[np.ndarray, list[list[int]]]:
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype="auto",
        trust_remote_code=trust_remote_code,
    )
    model.eval()
    model.to(device)
    embedding = model.get_input_embeddings()

    vectors: list[np.ndarray] = []
    token_ids_by_record: list[list[int]] = []
    for record in records:
        token_ids = tokenizer(record.text, add_special_tokens=False).input_ids
        if not token_ids:
            raise ValueError(f"No tokens produced for word prompt {record.text!r}")
        ids = torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(0)
        vector = embedding(ids).float().mean(dim=1).squeeze(0).cpu().numpy()
        vectors.append(vector)
        token_ids_by_record.append([int(token_id) for token_id in token_ids])

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.stack(vectors).astype(np.float32, copy=False), token_ids_by_record


def fit_pca(matrix: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    centered = matrix.astype(np.float32, copy=False) - matrix.mean(axis=0, keepdims=True)
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    components = vt[:2]
    coordinates = centered @ components.T
    variances = singular_values**2
    total = float(variances.sum())
    explained = (
        float(variances[0] / total) if total > 0 and len(variances) > 0 else 0.0,
        float(variances[1] / total) if total > 0 and len(variances) > 1 else 0.0,
    )
    return coordinates.astype(np.float32, copy=False), explained


def group_indices(records: list[PromptRecord]) -> dict[str, list[int]]:
    result: dict[str, list[int]] = {}
    for record in records:
        pair_group = str(record.metadata.get("pair_group"))
        result.setdefault(pair_group, []).append(record.sample_idx)
    return result


def pair_rows(records: list[PromptRecord]) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    manifests = build_pair_manifests(records, seed=0)
    tracked = manifests.tracked[manifests.tracked["pair_group"].isin(WORD_GROUPS)].copy()
    all_family = {
        group: frame.copy()
        for group, frame in manifests.all_family.items()
        if group in WORD_GROUPS
    }
    return tracked, all_family


def summary_row(
    *,
    model: str,
    embedding_source: str,
    metric: str,
    frame: pd.DataFrame,
    values: np.ndarray,
) -> dict[str, object]:
    summary = summarize_distances(values, [str(value) for value in frame["pair_id"].tolist()])
    first = frame.iloc[0]
    return {
        "model": model,
        "embedding_source": embedding_source,
        "pair_group": str(first["pair_group"]),
        "pair_family": str(first["pair_family"]),
        "pair_kind": str(first["pair_kind"]),
        "pair_scope": str(first["pair_scope"]),
        "metric": metric,
        "pair_count": summary.pair_count,
        "mean": summary.mean,
        "median": summary.median,
        "min": summary.min,
        "max": summary.max,
        "min_pair_id": summary.min_pair_id,
        "max_pair_id": summary.max_pair_id,
    }


def pair_index_array(frame: pd.DataFrame) -> np.ndarray:
    return frame[["sample_idx_a", "sample_idx_b"]].to_numpy(dtype=np.int32)


def compute_distances(
    *,
    model: str,
    embeddings: np.ndarray,
    records: list[PromptRecord],
    tracked: pd.DataFrame,
    all_family: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    family_indices = group_indices(records)
    summary_rows: list[dict[str, object]] = []
    long_rows: list[dict[str, object]] = []
    embedding_source = "mean_input_subtoken_embedding"

    for metric in METRICS:
        for _, group_frame in tracked.groupby(["pair_group", "pair_scope"], sort=True):
            pair_group = str(group_frame.iloc[0]["pair_group"])
            values = pair_distances(
                embeddings,
                pair_index_array(group_frame),
                metric,
                center_indices=family_indices.get(pair_group),
            )
            summary_rows.append(
                summary_row(
                    model=model,
                    embedding_source=embedding_source,
                    metric=metric,
                    frame=group_frame,
                    values=values,
                )
            )
            for row, distance in zip(group_frame.itertuples(index=False), values, strict=True):
                long_rows.append(
                    {
                        "model": model,
                        "embedding_source": embedding_source,
                        "pair_group": row.pair_group,
                        "pair_family": row.pair_family,
                        "pair_kind": row.pair_kind,
                        "pair_scope": row.pair_scope,
                        "metric": metric,
                        "pair_id": row.pair_id,
                        "sample_idx_a": int(row.sample_idx_a),
                        "sample_idx_b": int(row.sample_idx_b),
                        "distance": float(distance),
                    }
                )

        for pair_group, frame in all_family.items():
            values = pair_distances(
                embeddings,
                pair_index_array(frame),
                metric,
                center_indices=family_indices.get(pair_group),
            )
            summary = summarize_distances(values, [str(value) for value in frame["pair_id"].tolist()])
            first = frame.iloc[0]
            summary_rows.append(
                {
                    "model": model,
                    "embedding_source": embedding_source,
                    "pair_group": pair_group,
                    "pair_family": str(first["pair_family"]),
                    "pair_kind": str(first["pair_kind"]),
                    "pair_scope": "all_family_pairs",
                    "metric": metric,
                    "pair_count": summary.pair_count,
                    "mean": None,
                    "median": None,
                    "min": summary.min,
                    "max": summary.max,
                    "min_pair_id": summary.min_pair_id,
                    "max_pair_id": summary.max_pair_id,
                }
            )

    return pd.DataFrame(summary_rows), pd.DataFrame(long_rows)


def axis_limits(coordinates: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
    x_min, y_min = coordinates.min(axis=0)
    x_max, y_max = coordinates.max(axis=0)
    x_pad = max(float(x_max - x_min) * 0.08, 1e-3)
    y_pad = max(float(y_max - y_min) * 0.08, 1e-3)
    return (float(x_min - x_pad), float(x_max + x_pad)), (float(y_min - y_pad), float(y_max + y_pad))


def plot_pca(
    *,
    output_path: Path,
    coordinates: np.ndarray,
    records: list[PromptRecord],
    tracked: pd.DataFrame,
    explained: tuple[float, float],
) -> None:
    colors = {"word_random": "#616161", "word_correlated": "#1f77b4"}
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    for pair_group in ["word_random", "word_correlated"]:
        indices = [record.sample_idx for record in records if str(record.metadata.get("pair_group")) == pair_group]
        points = coordinates[indices]
        ax.scatter(
            points[:, 0],
            points[:, 1],
            s=34,
            alpha=0.72,
            label=pair_group,
            color=colors[pair_group],
            linewidths=0,
        )

    local = {record.sample_idx: record.sample_idx for record in records}
    pair_colors = plt.get_cmap("tab20").colors
    for pair_rank, row in enumerate(tracked.itertuples(index=False)):
        left = local.get(int(row.sample_idx_a))
        right = local.get(int(row.sample_idx_b))
        if left is None or right is None:
            continue
        segment = coordinates[[left, right]]
        color = pair_colors[pair_rank % len(pair_colors)]
        linewidth = 1.2 if row.pair_group == "word_correlated" else 0.7
        alpha = 0.78 if row.pair_group == "word_correlated" else 0.38
        ax.plot(segment[:, 0], segment[:, 1], color=color, linewidth=linewidth, alpha=alpha)

    xlim, ylim = axis_limits(coordinates)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(
        "GPT-2 direct word embeddings: SimLex word controls\n"
        f"mean-pooled input subtokens; PC1+PC2={explained[0]:.2%}+{explained[1]:.2%}"
    )
    ax.grid(alpha=0.18)
    ax.legend(frameon=False)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    records = word_records(load_prompt_records(args.prompts))
    embeddings, token_ids_by_record = extract_mean_input_embeddings(
        records,
        model_name=args.model,
        device=detect_device(args.device),
        trust_remote_code=args.trust_remote_code,
    )
    tracked, all_family = pair_rows(records)
    coordinates, explained = fit_pca(embeddings)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata_rows = []
    for record, token_ids, point in zip(records, token_ids_by_record, coordinates, strict=True):
        metadata_rows.append(
            {
                "sample_idx": record.sample_idx,
                "id": record.metadata.get("id", ""),
                "text": record.text,
                "pair_group": record.metadata.get("pair_group", ""),
                "source_dataset": record.metadata.get("source_dataset", ""),
                "source_word_pair": record.metadata.get("source_word_pair", ""),
                "word_similarity_score": record.metadata.get("word_similarity_score", ""),
                "token_ids": json.dumps(token_ids),
                "token_count": len(token_ids),
                "pc1": float(point[0]),
                "pc2": float(point[1]),
            }
        )

    pd.DataFrame(metadata_rows).to_csv(out_dir / "word_embedding_pca_coordinates.csv", index=False)
    tracked.to_csv(out_dir / "word_pair_manifest.csv", index=False)
    summary, long = compute_distances(model=args.model, embeddings=embeddings, records=records, tracked=tracked, all_family=all_family)
    summary.to_csv(out_dir / "word_embedding_distance_summary.csv", index=False)
    long.to_csv(out_dir / "word_embedding_pair_distances_long.csv", index=False)
    plot_pca(output_path=out_dir / "word_embedding_pca.png", coordinates=coordinates, records=records, tracked=tracked, explained=explained)

    with (out_dir / "word_embedding_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "model": args.model,
                "prompts": args.prompts,
                "embedding_source": "mean_input_subtoken_embedding",
                "word_count": len(records),
                "pca_explained_pc1": explained[0],
                "pca_explained_pc2": explained[1],
                "outputs": {
                    "coordinates": str(out_dir / "word_embedding_pca_coordinates.csv"),
                    "pair_manifest": str(out_dir / "word_pair_manifest.csv"),
                    "distance_summary": str(out_dir / "word_embedding_distance_summary.csv"),
                    "pair_distances": str(out_dir / "word_embedding_pair_distances_long.csv"),
                    "pca_figure": str(out_dir / "word_embedding_pca.png"),
                },
            },
            handle,
            indent=2,
        )
    print(f"wrote word embedding diagnostics to {out_dir}")


if __name__ == "__main__":
    main()
