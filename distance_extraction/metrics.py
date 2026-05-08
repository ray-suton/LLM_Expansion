"""Distance metric transforms and exact pairwise summaries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from distance_extraction.config import MetricName


@dataclass(frozen=True)
class PairSummary:
    pair_count: int
    mean: float
    median: float
    min: float
    max: float
    min_pair_id: str
    max_pair_id: str


def centroid(x: np.ndarray) -> np.ndarray:
    if len(x) == 0:
        raise ValueError("Cannot compute centroid of an empty matrix")
    return np.asarray(x, dtype=np.float32).mean(axis=0, keepdims=True)


def center_vectors(x: np.ndarray, center_indices: np.ndarray | None = None) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32, order="C")
    center_source = x32 if center_indices is None else x32[np.asarray(center_indices, dtype=np.int32)]
    return (x32 - centroid(center_source)).astype(np.float32, copy=False)


def _safe_normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.where(norms > eps, norms, 1.0)).astype(np.float32, copy=False)


def metric_vectors(x: np.ndarray, metric: MetricName, center_indices: np.ndarray | None = None) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32, order="C")
    if metric in {"centered_l2", "centered_cosine"}:
        return center_vectors(x32, center_indices=center_indices)
    return x32


def pair_distances(
    x: np.ndarray,
    pairs: np.ndarray,
    metric: MetricName,
    center_indices: np.ndarray | None = None,
) -> np.ndarray:
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError(f"Expected [num_pairs, 2] pair indices, got {pairs.shape}")
    vectors = metric_vectors(x, metric, center_indices=center_indices)
    left = vectors[pairs[:, 0]]
    right = vectors[pairs[:, 1]]
    if metric in {"raw_cosine", "centered_cosine"}:
        left_norm = _safe_normalize_rows(left)
        right_norm = _safe_normalize_rows(right)
        sims = np.sum(left_norm * right_norm, axis=1, dtype=np.float32)
        return np.clip(1.0 - sims, 0.0, 2.0).astype(np.float32, copy=False)
    return np.linalg.norm(left - right, axis=1).astype(np.float32, copy=False)


def summarize_distances(values: np.ndarray, pair_ids: Sequence[str]) -> PairSummary:
    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0:
        raise ValueError("Need at least one distance value")
    if len(pair_ids) != arr.size:
        raise ValueError("pair_ids must align with values")
    min_pos = int(np.argmin(arr))
    max_pos = int(np.argmax(arr))
    return PairSummary(
        pair_count=int(arr.size),
        mean=float(arr.mean(dtype=np.float64)),
        median=float(np.median(arr)),
        min=float(arr[min_pos]),
        max=float(arr[max_pos]),
        min_pair_id=str(pair_ids[min_pos]),
        max_pair_id=str(pair_ids[max_pos]),
    )
