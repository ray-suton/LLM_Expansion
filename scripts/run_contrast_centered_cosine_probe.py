#!/usr/bin/env python3
"""Probe centered-cosine contrasts with non-family centering.

This rough experiment compares the old family-centered cosine surface against
two broader centering choices:

- contrast_center: centroid over both prompt groups in a comparison
- suite_center: centroid over every prompt in the loaded prompt suite
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from distance_extraction.config import DistanceRunConfig
from distance_extraction.hidden_states import HiddenStateExtractor
from distance_extraction.metrics import pair_distances, summarize_distances
from distance_extraction.pairs import build_pair_manifests
from distance_extraction.prompts import load_prompt_records, subsample_prompt_records


@dataclass(frozen=True)
class ModelSpec:
    model: str
    slug: str
    batch_size: int
    trust_remote_code: bool = False


MODEL_SPECS = {
    "gpt2": ModelSpec("openai-community/gpt2", "gpt2", batch_size=8),
    "phi4mini": ModelSpec("microsoft/Phi-4-mini-instruct", "phi4mini", batch_size=1),
    "mistral7b": ModelSpec("mistralai/Mistral-7B-v0.1", "mistral7b", batch_size=1),
    "gemma3_12b": ModelSpec("google/gemma-3-12b-pt", "gemma3_12b", batch_size=1),
}


CONTRASTS = [
    ("stsb_low_minus_high", "stsb_high_similarity", "stsb_low_similarity", "high", "low"),
    ("ag_cross_minus_same", "ag_news_same_topic", "ag_news_cross_topic", "same", "cross"),
    (
        "mind_random_minus_same",
        "mind_news_same_category",
        "mind_news_random_64_category",
        "same",
        "random",
    ),
    ("simlex_random_minus_correlated", "word_correlated", "word_random", "correlated", "random"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prompts",
        default="prompt_suites/external_prompt_suite_stsb_agnews_words_512.jsonl",
    )
    parser.add_argument("--out_dir", default="out/pass_2026-05-08/contrast_centered_cosine_full_4model")
    parser.add_argument("--models", nargs="+", default=list(MODEL_SPECS), choices=sorted(MODEL_SPECS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--extraction_mode", choices=("mean_pool", "last_token"), default="mean_pool")
    parser.add_argument("--max_prompts", type=int, default=None)
    return parser.parse_args()


def pair_indices(frame: pd.DataFrame) -> np.ndarray:
    return frame[["sample_idx_a", "sample_idx_b"]].to_numpy(dtype=np.int32)


def center_index_array(values: list[int] | np.ndarray) -> np.ndarray:
    return np.asarray(sorted({int(value) for value in values}), dtype=np.int32)


def family_indices_by_group(records) -> dict[str, np.ndarray]:
    grouped: dict[str, list[int]] = {}
    for record in records:
        pair_group = str(record.metadata.get("pair_group", ""))
        if pair_group:
            grouped.setdefault(pair_group, []).append(record.sample_idx)
    return {group: center_index_array(indices) for group, indices in grouped.items()}


def tracked_frame_for_group(pair_manifests, group: str) -> pd.DataFrame:
    frame = pair_manifests.tracked
    selected = frame[frame["pair_group"] == group].copy()
    if selected.empty:
        selected = pair_manifests.all_family.get(group, pd.DataFrame()).copy()
    if selected.empty:
        raise ValueError(f"No pair frame found for group: {group}")
    return selected


def compute_summary_rows(*, model_slug: str, encoded, pair_manifests) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    family_indices = family_indices_by_group(encoded.records)
    suite_indices = np.arange(len(encoded.records), dtype=np.int32)
    summary_rows: list[dict[str, object]] = []
    final_rows: list[dict[str, object]] = []
    final_layer = max(info.layer_index for info in encoded.layer_infos if info.layer_type == "transformer")

    for contrast_id, related_group, control_group, related_label, control_label in CONTRASTS:
        related_frame = tracked_frame_for_group(pair_manifests, related_group)
        control_frame = tracked_frame_for_group(pair_manifests, control_group)
        contrast_indices = center_index_array(
            list(family_indices[related_group]) + list(family_indices[control_group])
        )
        center_scopes = {
            "family_center": {
                related_group: family_indices[related_group],
                control_group: family_indices[control_group],
            },
            "contrast_center": {
                related_group: contrast_indices,
                control_group: contrast_indices,
            },
            "suite_center": {
                related_group: suite_indices,
                control_group: suite_indices,
            },
        }

        for layer_info, layer_state in zip(encoded.layer_infos, encoded.layer_states, strict=True):
            values_by_scope: dict[str, dict[str, float]] = {}
            for center_scope, group_centers in center_scopes.items():
                group_summaries: dict[str, object] = {}
                for group, condition, frame in [
                    (related_group, related_label, related_frame),
                    (control_group, control_label, control_frame),
                ]:
                    distances = pair_distances(
                        layer_state,
                        pair_indices(frame),
                        "centered_cosine",
                        center_indices=group_centers[group],
                    )
                    summary = summarize_distances(distances, [str(value) for value in frame["pair_id"].tolist()])
                    row = {
                        "model_slug": model_slug,
                        "model": encoded.extraction_description,
                        "extraction_mode": encoded.extraction_mode,
                        "layer_index": layer_info.layer_index,
                        "layer_type": layer_info.layer_type,
                        "source_hidden_state_index": layer_info.source_hidden_state_index,
                        "contrast_id": contrast_id,
                        "center_scope": center_scope,
                        "condition": condition,
                        "pair_group": group,
                        "pair_scope": str(frame.iloc[0]["pair_scope"]),
                        "center_prompt_count": int(len(group_centers[group])),
                        "pair_count": summary.pair_count,
                        "mean": summary.mean,
                        "median": summary.median,
                        "min": summary.min,
                        "max": summary.max,
                    }
                    summary_rows.append(row)
                    group_summaries[condition] = summary.mean

                gap = float(group_summaries[control_label]) - float(group_summaries[related_label])
                values_by_scope[center_scope] = {
                    "related_mean": float(group_summaries[related_label]),
                    "control_mean": float(group_summaries[control_label]),
                    "gap_control_minus_related": gap,
                }
                if layer_info.layer_index == final_layer and layer_info.layer_type == "transformer":
                    final_rows.append(
                        {
                            "model_slug": model_slug,
                            "extraction_mode": encoded.extraction_mode,
                            "contrast_id": contrast_id,
                            "center_scope": center_scope,
                            "related_group": related_group,
                            "control_group": control_group,
                            **values_by_scope[center_scope],
                        }
                    )

    return summary_rows, final_rows


def run_model(spec: ModelSpec, args: argparse.Namespace) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    config = DistanceRunConfig(
        model=spec.model,
        prompts=Path(args.prompts),
        out_dir=Path(args.out_dir) / spec.slug,
        metrics=("centered_cosine",),
        device=args.device,
        max_length=args.max_length,
        batch_size=spec.batch_size,
        seed=args.seed,
        extraction_mode=args.extraction_mode,
        trust_remote_code=spec.trust_remote_code,
        max_prompts=args.max_prompts,
    )
    records = subsample_prompt_records(load_prompt_records(config.prompts), config.max_prompts, config.seed)
    started_at = datetime.now(timezone.utc).isoformat()
    encoded = HiddenStateExtractor(config).extract(records)
    pair_manifests = build_pair_manifests(encoded.records, config.seed)
    summary_rows, final_rows = compute_summary_rows(
        model_slug=spec.slug,
        encoded=encoded,
        pair_manifests=pair_manifests,
    )
    finished_at = datetime.now(timezone.utc).isoformat()
    status = {
        "model": spec.model,
        "slug": spec.slug,
        "status": "ok",
        "started_at": started_at,
        "finished_at": finished_at,
        "config": {
            **asdict(config),
            "prompts": str(config.prompts),
            "out_dir": str(config.out_dir),
        },
        "prompt_count": len(encoded.records),
        "layer_count": len(encoded.layer_infos),
    }
    return summary_rows, final_rows, status


def write_brief(out_dir: Path, final_frame: pd.DataFrame, statuses: list[dict[str, object]]) -> None:
    lines = [
        "# Contrast-Centered Cosine Probe",
        "",
        f"{len(statuses)}-model contrast-centered pass using the current 512-prompt external suite.",
        "",
        "Primary new surface: `contrast_center`, where centered cosine uses the",
        "centroid of both prompt groups being compared. `family_center` is the",
        "old baseline, and `suite_center` uses all prompts in the suite.",
        "",
        "## Models",
        "",
    ]
    for status in statuses:
        lines.append(f"- `{status['slug']}`: `{status['model']}`; prompts={status['prompt_count']}; layers={status['layer_count']}")

    lines.extend(["", "## Final-Layer Gaps", ""])
    pivot = final_frame.pivot_table(
        index=["contrast_id", "center_scope"],
        columns="model_slug",
        values="gap_control_minus_related",
        aggfunc="mean",
    ).reset_index()
    lines.append(pivot.to_markdown(index=False, floatfmt=".4f"))

    lines.extend(["", "## Reading", ""])
    contrast_only = final_frame[final_frame["center_scope"] == "contrast_center"]
    for contrast_id, group in contrast_only.groupby("contrast_id", sort=True):
        avg_gap = mean(float(value) for value in group["gap_control_minus_related"])
        direction = "positive" if avg_gap > 0 else "negative"
        lines.append(f"- `{contrast_id}`: average contrast-centered gap is `{avg_gap:.4f}` ({direction}).")
    lines.append("")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "contrast_centered_cosine_brief.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_summary_rows: list[dict[str, object]] = []
    all_final_rows: list[dict[str, object]] = []
    statuses: list[dict[str, object]] = []

    for slug in args.models:
        spec = MODEL_SPECS[slug]
        print(f"Running {slug} ({spec.model})", flush=True)
        summary_rows, final_rows, status = run_model(spec, args)
        all_summary_rows.extend(summary_rows)
        all_final_rows.extend(final_rows)
        statuses.append(status)

    summary_frame = pd.DataFrame(all_summary_rows)
    final_frame = pd.DataFrame(all_final_rows)
    summary_frame.to_csv(out_dir / "contrast_centered_cosine_layerwise_summary.csv", index=False)
    final_frame.to_csv(out_dir / "contrast_centered_cosine_final_layer_gaps.csv", index=False)
    with (out_dir / "contrast_centered_cosine_status.json").open("w", encoding="utf-8") as handle:
        json.dump(statuses, handle, indent=2)
    write_brief(out_dir, final_frame, statuses)
    print(f"Wrote outputs to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
