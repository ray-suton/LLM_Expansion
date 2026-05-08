"""Reusable distance extraction components for the workshop experiments.

Keep this package initializer lightweight. Model-runtime imports such as
`transformers` live in `distance_extraction.hidden_states` and should not be
required for prompt, pair, or metric smoke tests.
"""

from distance_extraction.config import (
    DEFAULT_EXTRACTION_MODE,
    DEFAULT_METRICS,
    BlockComponent,
    DistanceRunConfig,
    ExtractionMode,
    LayerInfo,
    MetricName,
)
from distance_extraction.prompts import PromptRecord, load_prompt_records, subsample_prompt_records

__all__ = [
    "DEFAULT_METRICS",
    "DEFAULT_EXTRACTION_MODE",
    "BlockComponent",
    "DistanceRunConfig",
    "ExtractionMode",
    "LayerInfo",
    "MetricName",
    "PromptRecord",
    "load_prompt_records",
    "subsample_prompt_records",
]
