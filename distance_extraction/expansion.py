"""Expansion-rate summaries from layerwise pair-distance outputs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

EPSILON = 1e-12
RESIDUAL_LAYER_TYPES = {"embedding", "transformer"}
COMPONENT_LAYER_TYPES = {"attention", "mlp"}

PAIR_ID_COLUMNS = [
    "model_slug",
    "model",
    "extraction_mode",
    "extraction_description",
    "pair_group",
    "pair_family",
    "pair_kind",
    "pair_scope",
    "metric",
    "pair_id",
    "sample_idx_a",
    "sample_idx_b",
]

SUMMARY_GROUP_COLUMNS = [
    "model_slug",
    "model",
    "extraction_mode",
    "extraction_description",
    "transition_kind",
    "component",
    "from_layer_index",
    "to_layer_index",
    "from_layer_type",
    "to_layer_type",
    "metric",
    "pair_group",
    "pair_family",
    "pair_kind",
    "pair_scope",
]


@dataclass(frozen=True)
class ExpansionRateResult:
    pair_expansion_rates: pd.DataFrame
    family_expansion_summary: pd.DataFrame


def model_slug_from_dir(model_dir: str | Path) -> str:
    name = Path(model_dir).name
    if "_distance_" in name:
        return name.split("_distance_", 1)[0]
    return name


def load_pair_distance_frames(model_dirs: Iterable[str | Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for model_dir in model_dirs:
        path = Path(model_dir) / "layerwise_pair_distances_long.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path)
        frame["model_slug"] = model_slug_from_dir(model_dir)
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _safe_rate(
    current: pd.Series,
    previous: pd.Series,
    min_previous_distance: float = EPSILON,
) -> pd.Series:
    denominator = previous.where(previous.abs() > min_previous_distance, np.nan)
    return current / denominator


def _transition_frame(
    *,
    current: pd.DataFrame,
    previous: pd.DataFrame,
    transition_kind: str,
    component: str,
    min_previous_distance: float,
) -> pd.DataFrame:
    current = current.copy()
    previous = previous.copy()
    current["from_layer_index"] = current["layer_index"] - 1
    previous = previous.rename(
        columns={
            "layer_index": "from_layer_index",
            "layer_type": "from_layer_type",
            "source_hidden_state_index": "from_source_hidden_state_index",
            "distance": "previous_distance",
        }
    )

    merge_columns = [column for column in PAIR_ID_COLUMNS if column in current.columns and column in previous.columns]
    merge_columns.append("from_layer_index")
    merged = current.merge(
        previous[
            merge_columns
            + [
                "from_layer_type",
                "from_source_hidden_state_index",
                "previous_distance",
            ]
        ],
        on=merge_columns,
        how="inner",
    )
    if merged.empty:
        return merged

    merged = merged.rename(
        columns={
            "layer_index": "to_layer_index",
            "layer_type": "to_layer_type",
            "source_hidden_state_index": "to_source_hidden_state_index",
            "distance": "current_distance",
        }
    )
    merged["transition_kind"] = transition_kind
    merged["component"] = component
    merged["delta_distance"] = merged["current_distance"] - merged["previous_distance"]
    merged["previous_distance_too_small"] = merged["previous_distance"].abs() <= min_previous_distance
    merged["expansion_rate"] = _safe_rate(
        merged["current_distance"],
        merged["previous_distance"],
        min_previous_distance=min_previous_distance,
    )
    merged["log_expansion_rate"] = merged["expansion_rate"].map(
        lambda value: math.log(value) if pd.notna(value) and value > 0 else np.nan
    )

    ordered = [
        "model_slug",
        "model",
        "extraction_mode",
        "extraction_description",
        "transition_kind",
        "component",
        "from_layer_index",
        "to_layer_index",
        "from_layer_type",
        "to_layer_type",
        "from_source_hidden_state_index",
        "to_source_hidden_state_index",
        "metric",
        "pair_group",
        "pair_family",
        "pair_kind",
        "pair_scope",
        "pair_id",
        "sample_idx_a",
        "sample_idx_b",
        "previous_distance",
        "current_distance",
        "delta_distance",
        "previous_distance_too_small",
        "expansion_rate",
        "log_expansion_rate",
    ]
    return merged[[column for column in ordered if column in merged.columns]]


def compute_pair_expansion_rates(
    pair_distances_long: pd.DataFrame,
    min_previous_distance: float = EPSILON,
) -> pd.DataFrame:
    """Compute per-pair distance expansion between adjacent residual surfaces.

    If attention/MLP component rows are present, also compute each component's
    pair-distance magnitude relative to the residual stream entering that
    transformer block. Component rows are module-output delta surfaces; they are
    not post-residual states.
    """

    if pair_distances_long.empty:
        return pd.DataFrame()
    if "model_slug" not in pair_distances_long.columns:
        pair_distances_long = pair_distances_long.copy()
        pair_distances_long["model_slug"] = ""

    residual = pair_distances_long[pair_distances_long["layer_type"].isin(RESIDUAL_LAYER_TYPES)].copy()
    transformer = residual[residual["layer_type"] == "transformer"].copy()
    frames = [
        _transition_frame(
            current=transformer,
            previous=residual,
            transition_kind="residual_block",
            component="residual_stream",
            min_previous_distance=min_previous_distance,
        )
    ]

    for component in sorted(COMPONENT_LAYER_TYPES):
        component_rows = pair_distances_long[pair_distances_long["layer_type"] == component].copy()
        if component_rows.empty:
            continue
        frames.append(
            _transition_frame(
                current=component_rows,
                previous=residual,
                transition_kind=f"{component}_component",
                component=component,
                min_previous_distance=min_previous_distance,
            )
        )

    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def summarize_expansion_rates(
    pair_expansion_rates: pd.DataFrame,
    min_previous_distance: float = EPSILON,
) -> pd.DataFrame:
    if pair_expansion_rates.empty:
        return pd.DataFrame()

    group_columns = [column for column in SUMMARY_GROUP_COLUMNS if column in pair_expansion_rates.columns]
    grouped = pair_expansion_rates.groupby(group_columns, dropna=False, sort=True)
    summary = grouped.agg(
        pair_count=("expansion_rate", "size"),
        valid_expansion_count=("expansion_rate", "count"),
        previous_distance_too_small_count=("previous_distance_too_small", "sum"),
        previous_mean_distance=("previous_distance", "mean"),
        current_mean_distance=("current_distance", "mean"),
        delta_mean_distance=("delta_distance", "mean"),
        expansion_rate_mean=("expansion_rate", "mean"),
        expansion_rate_median=("expansion_rate", "median"),
        expansion_rate_min=("expansion_rate", "min"),
        expansion_rate_max=("expansion_rate", "max"),
        log_expansion_rate_mean=("log_expansion_rate", "mean"),
        log_expansion_rate_median=("log_expansion_rate", "median"),
    ).reset_index()
    summary["mean_distance_ratio"] = _safe_rate(
        summary["current_mean_distance"],
        summary["previous_mean_distance"],
        min_previous_distance=min_previous_distance,
    )
    return summary


def compute_expansion_rate_result(
    pair_distances_long: pd.DataFrame,
    min_previous_distance: float = EPSILON,
) -> ExpansionRateResult:
    pair_rates = compute_pair_expansion_rates(
        pair_distances_long,
        min_previous_distance=min_previous_distance,
    )
    return ExpansionRateResult(
        pair_expansion_rates=pair_rates,
        family_expansion_summary=summarize_expansion_rates(
            pair_rates,
            min_previous_distance=min_previous_distance,
        ),
    )
