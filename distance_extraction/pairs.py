"""Pair manifest construction for sampled and designed prompt families."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from distance_extraction.config import PairScope
from distance_extraction.prompts import PromptRecord


@dataclass(frozen=True)
class PairCollection:
    scope: PairScope
    frame: pd.DataFrame

    @property
    def indices(self) -> np.ndarray:
        if self.frame.empty:
            return np.empty((0, 2), dtype=np.int32)
        return self.frame[["sample_idx_a", "sample_idx_b"]].to_numpy(dtype=np.int32)

    @property
    def pair_ids(self) -> list[str]:
        if self.frame.empty:
            return []
        return [str(value) for value in self.frame["pair_id"].tolist()]


@dataclass(frozen=True)
class PairManifests:
    tracked: pd.DataFrame
    all_family: dict[str, pd.DataFrame]


def unordered_pair_indices(num_points: int) -> np.ndarray:
    if num_points < 2:
        raise ValueError("Need at least 2 points for pair indexing")
    left, right = np.triu_indices(num_points, k=1)
    return np.stack([left, right], axis=1).astype(np.int32, copy=False)


def _record_value(record: PromptRecord, key: str, default: object = "") -> object:
    return record.metadata.get(key, default)


def _record_str(record: PromptRecord, key: str, default: object = "") -> str:
    return str(_record_value(record, key, default))


def _uses_exact_all_pair_summary(items: Sequence[PromptRecord]) -> bool:
    policies = {_record_str(item, "pair_summary_policy") for item in items}
    return "exact_constrained_all_pairs" in policies


def _sample_constraints(items: Sequence[PromptRecord]) -> set[str]:
    return {_record_str(item, "sample_constraint") for item in items}


def _pair_row(
    pair_id: str,
    pair_group: str,
    pair_family: str,
    pair_kind: str,
    pair_scope: PairScope,
    left: PromptRecord,
    right: PromptRecord,
) -> dict[str, object]:
    return {
        "pair_id": pair_id,
        "pair_group": pair_group,
        "pair_family": pair_family,
        "pair_kind": pair_kind,
        "pair_scope": pair_scope,
        "sample_idx_a": int(left.sample_idx),
        "sample_idx_b": int(right.sample_idx),
        "category_a": str(_record_value(left, "category")),
        "category_b": str(_record_value(right, "category")),
        "prompt_a": left.text,
        "prompt_b": right.text,
        "sample_constraint": _record_str(left, "sample_constraint"),
        "pair_summary_policy": _record_str(left, "pair_summary_policy"),
        "sampling_policy": _record_str(left, "sampling_policy"),
    }


def build_designed_pairs(records: Sequence[PromptRecord]) -> pd.DataFrame:
    grouped: dict[tuple[str, str], list[PromptRecord]] = {}
    for record in records:
        pair_group = _record_value(record, "pair_group", None)
        designed_pair_id = _record_value(record, "designed_pair_id", None)
        if pair_group is None or designed_pair_id is None:
            continue
        grouped.setdefault((str(pair_group), str(designed_pair_id)), []).append(record)

    rows: list[dict[str, object]] = []
    for (pair_group, designed_pair_id), items in sorted(grouped.items()):
        if len(items) == 1:
            continue
        if len(items) != 2:
            raise ValueError(
                f"Designed pair {pair_group}/{designed_pair_id} must contain exactly 2 prompts; "
                f"found {len(items)}"
            )
        ordered = sorted(items, key=lambda item: int(_record_value(item, "item_index_in_pair", item.sample_idx)))
        exemplar = ordered[0]
        rows.append(
            _pair_row(
                pair_id=designed_pair_id,
                pair_group=pair_group,
                pair_family=str(_record_value(exemplar, "pair_family", "generic")),
                pair_kind=str(_record_value(exemplar, "pair_kind", "designed")),
                pair_scope="designed_pairs",
                left=ordered[0],
                right=ordered[1],
            )
        )
    return pd.DataFrame(rows)


def build_sampled_pairs(records: Sequence[PromptRecord], seed: int) -> pd.DataFrame:
    grouped: dict[str, list[PromptRecord]] = {}
    for record in records:
        if str(_record_value(record, "pair_selection", "")) != "sampled":
            continue
        pair_group = _record_value(record, "pair_group", None)
        if pair_group is None:
            continue
        grouped.setdefault(str(pair_group), []).append(record)

    rows: list[dict[str, object]] = []
    for group_idx, (pair_group, items) in enumerate(sorted(grouped.items())):
        if len(items) < 2:
            continue
        if _uses_exact_all_pair_summary(items):
            continue
        requested_counts = {int(_record_value(item, "sampled_pair_count", 0) or 0) for item in items}
        requested_counts.discard(0)
        requested_count = requested_counts.pop() if requested_counts else len(items) // 2
        if requested_counts:
            raise ValueError(f"Conflicting sampled_pair_count values in {pair_group}")
        requested_count = min(requested_count, len(items) // 2)
        if requested_count * 2 > len(items):
            raise ValueError(f"Sampled pair count {requested_count} is too large for {pair_group}")

        rng = np.random.default_rng(seed + group_idx)
        sample_constraints = _sample_constraints(items)
        require_category_disjoint = "category_disjoint" in sample_constraints
        require_macro_disjoint = "macro_disjoint" in sample_constraints
        selected_pairs = sample_non_overlapping_pairs(
            items,
            requested_count=requested_count,
            rng=rng,
            require_category_disjoint=require_category_disjoint,
            require_macro_disjoint=require_macro_disjoint,
        )
        for pair_rank, (left, right) in enumerate(selected_pairs):
            exemplar = items[0]
            rows.append(
                _pair_row(
                    pair_id=f"{pair_group}_sampled_{pair_rank:03d}",
                    pair_group=pair_group,
                    pair_family=str(_record_value(exemplar, "pair_family", "generic")),
                    pair_kind=str(_record_value(exemplar, "pair_kind", "sampled")),
                    pair_scope="sampled_pairs",
                    left=left,
                    right=right,
                )
            )
    return pd.DataFrame(rows)


def valid_candidate_pairs(
    items: Sequence[PromptRecord],
    *,
    require_category_disjoint: bool,
    require_macro_disjoint: bool = False,
) -> list[tuple[int, int]]:
    candidate_pairs: list[tuple[int, int]] = []
    for left_idx in range(len(items)):
        left_category = _record_str(items[left_idx], "category")
        left_macro = _record_str(items[left_idx], "macro_domain", left_category)
        for right_idx in range(left_idx + 1, len(items)):
            right_category = _record_str(items[right_idx], "category")
            right_macro = _record_str(items[right_idx], "macro_domain", right_category)
            if require_category_disjoint and left_category == right_category:
                continue
            if require_macro_disjoint and left_macro == right_macro:
                continue
            candidate_pairs.append((left_idx, right_idx))
    return candidate_pairs


def sample_non_overlapping_pairs(
    items: Sequence[PromptRecord],
    *,
    requested_count: int,
    rng: np.random.Generator,
    require_category_disjoint: bool,
    require_macro_disjoint: bool = False,
) -> list[tuple[PromptRecord, PromptRecord]]:
    """Sample a deterministic matching, optionally requiring distinct categories."""

    candidate_pairs = valid_candidate_pairs(
        items,
        require_category_disjoint=require_category_disjoint,
        require_macro_disjoint=require_macro_disjoint,
    )

    order = np.arange(len(candidate_pairs), dtype=np.int32)
    rng.shuffle(order)
    used: set[int] = set()
    selected: list[tuple[PromptRecord, PromptRecord]] = []
    for candidate_idx in order:
        left_idx, right_idx = candidate_pairs[int(candidate_idx)]
        if left_idx in used or right_idx in used:
            continue
        used.add(left_idx)
        used.add(right_idx)
        selected.append((items[left_idx], items[right_idx]))
        if len(selected) == requested_count:
            return selected

    constraints = []
    if require_category_disjoint:
        constraints.append("category-disjoint")
    if require_macro_disjoint:
        constraints.append("macro-disjoint")
    constraint = f" {' and '.join(constraints)}" if constraints else ""
    raise ValueError(
        f"Could only sample {len(selected)} non-overlapping{constraint} pairs; "
        f"requested {requested_count}"
    )


def build_all_family_pairs(records: Sequence[PromptRecord]) -> dict[str, pd.DataFrame]:
    grouped: dict[str, list[PromptRecord]] = {}
    for record in records:
        if str(_record_value(record, "pair_selection", "")) != "sampled":
            continue
        pair_group = _record_value(record, "pair_group", None)
        if pair_group is not None:
            grouped.setdefault(str(pair_group), []).append(record)

    result: dict[str, pd.DataFrame] = {}
    for pair_group, items in sorted(grouped.items()):
        if len(items) < 2:
            continue
        sample_constraints = _sample_constraints(items)
        require_category_disjoint = "category_disjoint" in sample_constraints
        require_macro_disjoint = "macro_disjoint" in sample_constraints
        pair_indices = valid_candidate_pairs(
            items,
            require_category_disjoint=require_category_disjoint,
            require_macro_disjoint=require_macro_disjoint,
        )
        if not pair_indices:
            raise ValueError(f"No valid all-family pairs could be built for {pair_group}")
        rows = []
        exemplar = items[0]
        for pair_rank, pair in enumerate(pair_indices):
            left = items[int(pair[0])]
            right = items[int(pair[1])]
            rows.append(
                _pair_row(
                    pair_id=f"{pair_group}_all_{pair_rank:05d}",
                    pair_group=pair_group,
                    pair_family=str(_record_value(exemplar, "pair_family", "generic")),
                    pair_kind=str(_record_value(exemplar, "pair_kind", "sampled")),
                    pair_scope="all_family_pairs",
                    left=left,
                    right=right,
                )
            )
        result[pair_group] = pd.DataFrame(rows)
    return result


def build_pair_manifests(records: Sequence[PromptRecord], seed: int) -> PairManifests:
    designed = build_designed_pairs(records)
    sampled = build_sampled_pairs(records, seed)
    tracked_parts = [frame for frame in [designed, sampled] if not frame.empty]
    tracked = pd.concat(tracked_parts, ignore_index=True) if tracked_parts else pd.DataFrame()
    return PairManifests(tracked=tracked, all_family=build_all_family_pairs(records))
