#!/usr/bin/env python3
"""Smoke-test MIND same-vs-random hidden-vector norm growth."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from distance_extraction.config import DistanceRunConfig
from distance_extraction.hidden_states import HiddenStateExtractor
from distance_extraction.prompts import PromptRecord, load_prompt_records, reindex_prompt_records

DEFAULT_GROUPS = ("mind_news_same_category", "mind_news_random_64_category")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="openai-community/gpt2")
    parser.add_argument("--model_slug", default="gpt2")
    parser.add_argument("--prompts", default="prompt_suites/external_prompt_suite_stsb_agnews_words_512.jsonl")
    parser.add_argument("--out_dir", default="out/pass_2026-05-05/mind_norm_growth_smoke")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max_length", type=int, default=192)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--extraction_mode", choices=("mean_pool", "last_token"), default="mean_pool")
    parser.add_argument("--groups", nargs="+", default=list(DEFAULT_GROUPS))
    parser.add_argument("--trust_remote_code", action="store_true")
    return parser.parse_args()


def _filter_records(records: list[PromptRecord], groups: set[str]) -> list[PromptRecord]:
    selected = [
        record
        for record in records
        if str(record.metadata.get("pair_group", "")) in groups
    ]
    if not selected:
        raise ValueError(f"No prompts matched groups: {sorted(groups)}")
    return reindex_prompt_records(selected)


def _stats(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values, ddof=0)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write for {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    groups = set(args.groups)
    records = _filter_records(load_prompt_records(args.prompts), groups)
    config = DistanceRunConfig(
        model=args.model,
        prompts=Path(args.prompts),
        out_dir=out_dir,
        device=args.device,
        max_length=args.max_length,
        batch_size=args.batch_size,
        seed=args.seed,
        extraction_mode=args.extraction_mode,
        trust_remote_code=args.trust_remote_code,
    )
    started_at = datetime.now(timezone.utc).isoformat()
    encoded = HiddenStateExtractor(config).extract(records)
    finished_at = datetime.now(timezone.utc).isoformat()

    record_groups = np.array(
        [str(record.metadata.get("pair_group", "")) for record in encoded.records],
        dtype=object,
    )
    global_indices = np.arange(len(encoded.records))

    summary_rows: list[dict[str, object]] = []
    long_rows: list[dict[str, object]] = []
    for layer_info, layer_state in zip(encoded.layer_infos, encoded.layer_states, strict=True):
        raw_norms_all = np.linalg.norm(layer_state, axis=1)
        global_center = layer_state.mean(axis=0, keepdims=True)
        global_centered_norms_all = np.linalg.norm(layer_state - global_center, axis=1)

        for group in sorted(groups):
            group_indices = global_indices[record_groups == group]
            if len(group_indices) == 0:
                continue
            vectors = layer_state[group_indices]
            raw_norms = raw_norms_all[group_indices]
            global_centered_norms = global_centered_norms_all[group_indices]
            family_center = vectors.mean(axis=0, keepdims=True)
            family_centered_norms = np.linalg.norm(vectors - family_center, axis=1)

            raw_stats = _stats(raw_norms)
            family_stats = _stats(family_centered_norms)
            global_stats = _stats(global_centered_norms)
            summary_rows.append(
                {
                    "model": args.model,
                    "model_slug": args.model_slug,
                    "extraction_mode": encoded.extraction_mode,
                    "extraction_description": encoded.extraction_description,
                    "layer_index": layer_info.layer_index,
                    "layer_type": layer_info.layer_type,
                    "source_hidden_state_index": layer_info.source_hidden_state_index,
                    "pair_group": group,
                    "prompt_count": len(group_indices),
                    "raw_norm_mean": raw_stats["mean"],
                    "raw_norm_median": raw_stats["median"],
                    "raw_norm_std": raw_stats["std"],
                    "raw_norm_min": raw_stats["min"],
                    "raw_norm_max": raw_stats["max"],
                    "family_centered_norm_mean": family_stats["mean"],
                    "family_centered_norm_median": family_stats["median"],
                    "family_centered_norm_std": family_stats["std"],
                    "family_centered_norm_min": family_stats["min"],
                    "family_centered_norm_max": family_stats["max"],
                    "global_centered_norm_mean": global_stats["mean"],
                    "global_centered_norm_median": global_stats["median"],
                    "global_centered_norm_std": global_stats["std"],
                    "global_centered_norm_min": global_stats["min"],
                    "global_centered_norm_max": global_stats["max"],
                }
            )

            for local_position, sample_idx in enumerate(group_indices.tolist()):
                record = encoded.records[sample_idx]
                long_rows.append(
                    {
                        "model": args.model,
                        "model_slug": args.model_slug,
                        "extraction_mode": encoded.extraction_mode,
                        "layer_index": layer_info.layer_index,
                        "layer_type": layer_info.layer_type,
                        "source_hidden_state_index": layer_info.source_hidden_state_index,
                        "sample_idx": int(record.sample_idx),
                        "pair_group": group,
                        "category": str(record.metadata.get("category", "")),
                        "raw_norm": float(raw_norms[local_position]),
                        "family_centered_norm": float(family_centered_norms[local_position]),
                        "global_centered_norm": float(global_centered_norms[local_position]),
                    }
                )

    _write_csv(out_dir / "layerwise_prompt_norms_summary.csv", summary_rows)
    _write_csv(out_dir / "layerwise_prompt_norms_long.csv", long_rows)

    status = {
        "status": "ok",
        "started_at": started_at,
        "finished_at": finished_at,
        "config": {
            **asdict(config),
            "prompts": str(config.prompts),
            "out_dir": str(config.out_dir),
        },
        "groups": sorted(groups),
        "prompt_count": len(encoded.records),
        "summary_rows": len(summary_rows),
        "long_rows": len(long_rows),
        "outputs": {
            "summary": str(out_dir / "layerwise_prompt_norms_summary.csv"),
            "long": str(out_dir / "layerwise_prompt_norms_long.csv"),
        },
    }
    with (out_dir / "norm_growth_status.json").open("w", encoding="utf-8") as handle:
        json.dump(status, handle, indent=2)

    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
