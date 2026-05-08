"""Configuration and shared constants for distance extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

MetricName = Literal["raw_l2", "raw_cosine", "centered_l2", "centered_cosine"]
ExtractionMode = Literal["mean_pool", "last_token"]
LayerType = Literal["embedding", "transformer", "attention", "mlp"]
BlockComponent = Literal["attention", "mlp"]
PairScope = Literal["sampled_pairs", "designed_pairs", "all_family_pairs"]

DEFAULT_METRICS: tuple[MetricName, ...] = (
    "raw_l2",
    "raw_cosine",
    "centered_l2",
    "centered_cosine",
)
DEFAULT_EXTRACTION_MODE: ExtractionMode = "mean_pool"

EXTRACTION_MODE_DESCRIPTIONS: dict[ExtractionMode, str] = {
    "mean_pool": "mean of non-padding token hidden states",
    "last_token": "final non-padding token hidden state",
}


@dataclass(frozen=True)
class LayerInfo:
    """Metadata for one analyzed model representation layer."""

    layer_index: int
    layer_type: LayerType
    source_hidden_state_index: int


@dataclass(frozen=True)
class DistanceRunConfig:
    """Top-level configuration for one layerwise distance extraction run."""

    model: str
    prompts: Path
    out_dir: Path
    metrics: tuple[MetricName, ...] = DEFAULT_METRICS
    device: str = "auto"
    max_length: int = 256
    batch_size: int = 8
    distance_block: int = 256
    seed: int = 0
    extraction_mode: ExtractionMode = DEFAULT_EXTRACTION_MODE
    trust_remote_code: bool = False
    max_prompts: int | None = None
    exact_length: int | None = None
    include_embedding: bool = True
    include_final_transformer_output: bool = True
    capture_block_components: bool = False
