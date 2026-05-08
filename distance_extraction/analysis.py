"""Layerwise distance analysis without output side effects."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import pandas as pd

from distance_extraction.config import MetricName
from distance_extraction.metrics import pair_distances, summarize_distances
from distance_extraction.pairs import PairManifests

if TYPE_CHECKING:
    from distance_extraction.hidden_states import EncodedPromptSet


@dataclass(frozen=True)
class LayerwiseDistanceResult:
    pair_manifest: pd.DataFrame
    family_summary: pd.DataFrame
    pair_distances_long: pd.DataFrame
    family_extrema: pd.DataFrame
    extraction_mode: str
    extraction_description: str


def _pair_indices(frame: pd.DataFrame):
    return frame[["sample_idx_a", "sample_idx_b"]].to_numpy(dtype="int32")


def _family_indices_by_group(encoded: EncodedPromptSet) -> dict[str, list[int]]:
    grouped: dict[str, list[int]] = {}
    for record in encoded.records:
        pair_group = str(record.metadata.get("pair_group", ""))
        if pair_group:
            grouped.setdefault(pair_group, []).append(record.sample_idx)
    return grouped


def _uses_exact_all_pair_summary(frame: pd.DataFrame) -> bool:
    if "pair_summary_policy" not in frame.columns or frame.empty:
        return False
    return "exact_constrained_all_pairs" in {str(value) for value in frame["pair_summary_policy"].dropna()}


def _output_pair_manifest(pair_manifests: PairManifests) -> pd.DataFrame:
    exact_parts = [
        frame
        for frame in pair_manifests.all_family.values()
        if _uses_exact_all_pair_summary(frame)
    ]
    parts = [frame for frame in [pair_manifests.tracked, *exact_parts] if not frame.empty]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _summary_row(
    *,
    model: str,
    extraction_mode: str,
    extraction_description: str,
    layer_index: int,
    layer_type: str,
    source_hidden_state_index: int,
    metric: str,
    frame: pd.DataFrame,
    values,
) -> dict[str, object]:
    summary = summarize_distances(values, [str(value) for value in frame["pair_id"].tolist()])
    first = frame.iloc[0]
    return {
        "model": model,
        "extraction_mode": extraction_mode,
        "extraction_description": extraction_description,
        "layer_index": layer_index,
        "layer_type": layer_type,
        "source_hidden_state_index": source_hidden_state_index,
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


def run_layerwise_distance_analysis(
    *,
    model: str,
    encoded: EncodedPromptSet,
    pair_manifests: PairManifests,
    metrics: Sequence[MetricName],
) -> LayerwiseDistanceResult:
    """Compute all requested layerwise distance summaries."""

    summary_rows: list[dict[str, object]] = []
    long_rows: list[dict[str, object]] = []
    extrema_rows: list[dict[str, object]] = []
    tracked = pair_manifests.tracked
    family_indices = _family_indices_by_group(encoded)
    extraction_mode = encoded.extraction_mode
    extraction_description = encoded.extraction_description

    for layer_info, layer_state in zip(encoded.layer_infos, encoded.layer_states, strict=True):
        for metric in metrics:
            if not tracked.empty:
                for _, group_frame in tracked.groupby(["pair_group", "pair_scope"], sort=True):
                    pair_group = str(group_frame.iloc[0]["pair_group"])
                    distances = pair_distances(
                        layer_state,
                        _pair_indices(group_frame),
                        metric,
                        center_indices=family_indices.get(pair_group),
                    )
                    summary_rows.append(
                        _summary_row(
                            model=model,
                            extraction_mode=extraction_mode,
                            extraction_description=extraction_description,
                            layer_index=layer_info.layer_index,
                            layer_type=layer_info.layer_type,
                            source_hidden_state_index=layer_info.source_hidden_state_index,
                            metric=metric,
                            frame=group_frame,
                            values=distances,
                        )
                    )
                    if str(group_frame.iloc[0]["pair_scope"]) == "designed_pairs":
                        summary = summarize_distances(
                            distances,
                            [str(value) for value in group_frame["pair_id"].tolist()],
                        )
                        first = group_frame.iloc[0]
                        extrema_rows.append(
                            {
                                "model": model,
                                "extraction_mode": extraction_mode,
                                "extraction_description": extraction_description,
                                "layer_index": layer_info.layer_index,
                                "layer_type": layer_info.layer_type,
                                "source_hidden_state_index": layer_info.source_hidden_state_index,
                                "pair_group": str(first["pair_group"]),
                                "pair_scope": "designed_pairs",
                                "metric": metric,
                                "min_pair_id": summary.min_pair_id,
                                "min_distance": summary.min,
                                "max_pair_id": summary.max_pair_id,
                                "max_distance": summary.max,
                                "pair_count": summary.pair_count,
                            }
                        )
                    for row, distance in zip(group_frame.itertuples(index=False), distances, strict=True):
                        long_rows.append(
                            {
                                "model": model,
                                "extraction_mode": extraction_mode,
                                "extraction_description": extraction_description,
                                "layer_index": layer_info.layer_index,
                                "layer_type": layer_info.layer_type,
                                "source_hidden_state_index": layer_info.source_hidden_state_index,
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

            for pair_group, all_pair_frame in pair_manifests.all_family.items():
                distances = pair_distances(
                    layer_state,
                    _pair_indices(all_pair_frame),
                    metric,
                    center_indices=family_indices.get(pair_group),
                )
                summary = summarize_distances(
                    distances,
                    [str(value) for value in all_pair_frame["pair_id"].tolist()],
                )
                first = all_pair_frame.iloc[0]
                exact_summary = _uses_exact_all_pair_summary(all_pair_frame)
                extrema_rows.append(
                    {
                        "model": model,
                        "extraction_mode": extraction_mode,
                        "extraction_description": extraction_description,
                        "layer_index": layer_info.layer_index,
                        "layer_type": layer_info.layer_type,
                        "source_hidden_state_index": layer_info.source_hidden_state_index,
                        "pair_group": pair_group,
                        "pair_scope": "all_family_pairs",
                        "metric": metric,
                        "min_pair_id": summary.min_pair_id,
                        "min_distance": summary.min,
                        "max_pair_id": summary.max_pair_id,
                        "max_distance": summary.max,
                        "pair_count": summary.pair_count,
                    }
                )
                summary_rows.append(
                    {
                        "model": model,
                        "extraction_mode": extraction_mode,
                        "extraction_description": extraction_description,
                        "layer_index": layer_info.layer_index,
                        "layer_type": layer_info.layer_type,
                        "source_hidden_state_index": layer_info.source_hidden_state_index,
                        "pair_group": pair_group,
                        "pair_family": str(first["pair_family"]),
                        "pair_kind": str(first["pair_kind"]),
                        "pair_scope": "all_family_pairs",
                        "metric": metric,
                        "pair_count": summary.pair_count,
                        "mean": summary.mean if exact_summary else None,
                        "median": summary.median if exact_summary else None,
                        "min": summary.min,
                        "max": summary.max,
                        "min_pair_id": summary.min_pair_id,
                        "max_pair_id": summary.max_pair_id,
                    }
                )
                if exact_summary:
                    for row, distance in zip(all_pair_frame.itertuples(index=False), distances, strict=True):
                        long_rows.append(
                            {
                                "model": model,
                                "extraction_mode": extraction_mode,
                                "extraction_description": extraction_description,
                                "layer_index": layer_info.layer_index,
                                "layer_type": layer_info.layer_type,
                                "source_hidden_state_index": layer_info.source_hidden_state_index,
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

    return LayerwiseDistanceResult(
        pair_manifest=_output_pair_manifest(pair_manifests),
        family_summary=pd.DataFrame(summary_rows),
        pair_distances_long=pd.DataFrame(long_rows),
        family_extrema=pd.DataFrame(extrema_rows),
        extraction_mode=extraction_mode,
        extraction_description=extraction_description,
    )
