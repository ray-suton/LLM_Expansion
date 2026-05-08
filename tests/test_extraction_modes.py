import numpy as np
import pandas as pd
import pytest
import torch

from distance_extraction.analysis import run_layerwise_distance_analysis
from distance_extraction.config import LayerInfo
from distance_extraction.hidden_states import EncodedPromptSet, pool_hidden_state
from distance_extraction.pairs import PairManifests
from distance_extraction.prompts import PromptRecord


def test_pool_hidden_state_uses_last_non_padding_token() -> None:
    hidden = torch.tensor(
        [
            [[1.0, 1.0], [2.0, 2.0], [99.0, 99.0], [99.0, 99.0]],
            [[99.0, 99.0], [3.0, 3.0], [4.0, 4.0], [99.0, 99.0]],
        ]
    )
    mask = torch.tensor([[1, 1, 0, 0], [0, 1, 1, 0]])

    pooled = pool_hidden_state(hidden, mask, "last_token")

    assert torch.equal(pooled, torch.tensor([[2.0, 2.0], [4.0, 4.0]]))


def test_pool_hidden_state_mean_pool_ignores_padding() -> None:
    hidden = torch.tensor(
        [
            [[1.0, 3.0], [3.0, 5.0], [99.0, 99.0]],
            [[2.0, 4.0], [99.0, 99.0], [99.0, 99.0]],
        ]
    )
    mask = torch.tensor([[1, 1, 0], [1, 0, 0]])

    pooled = pool_hidden_state(hidden, mask, "mean_pool")

    assert torch.equal(pooled, torch.tensor([[2.0, 4.0], [2.0, 4.0]]))


def test_pool_hidden_state_rejects_all_padding_last_token() -> None:
    hidden = torch.zeros((1, 2, 3))
    mask = torch.tensor([[0, 0]])

    with pytest.raises(ValueError, match="all-padding"):
        pool_hidden_state(hidden, mask, "last_token")

    with pytest.raises(ValueError, match="all-padding"):
        pool_hidden_state(hidden, mask, "mean_pool")


def test_analysis_outputs_include_extraction_mode_metadata() -> None:
    records = [
        PromptRecord(
            sample_idx=0,
            text="alpha",
            metadata={"pair_group": "toy", "pair_family": "toy_family"},
        ),
        PromptRecord(
            sample_idx=1,
            text="beta",
            metadata={"pair_group": "toy", "pair_family": "toy_family"},
        ),
    ]
    encoded = EncodedPromptSet(
        records=records,
        lengths=np.array([1, 1], dtype=np.int32),
        layer_states=[np.array([[0.0, 0.0], [3.0, 4.0]], dtype=np.float32)],
        layer_infos=[LayerInfo(layer_index=0, layer_type="embedding", source_hidden_state_index=0)],
        extraction_mode="mean_pool",
        extraction_description="mean of non-padding token hidden states",
    )
    pair_frame = pd.DataFrame(
        [
            {
                "pair_id": "toy_0",
                "pair_group": "toy",
                "pair_family": "toy_family",
                "pair_kind": "designed",
                "pair_scope": "designed_pairs",
                "sample_idx_a": 0,
                "sample_idx_b": 1,
                "category_a": "a",
                "category_b": "b",
                "prompt_a": "alpha",
                "prompt_b": "beta",
            }
        ]
    )

    result = run_layerwise_distance_analysis(
        model="toy-model",
        encoded=encoded,
        pair_manifests=PairManifests(tracked=pair_frame, all_family={}),
        metrics=("raw_l2",),
    )

    assert result.extraction_mode == "mean_pool"
    assert result.family_summary["extraction_mode"].tolist() == ["mean_pool"]
    assert result.pair_distances_long["extraction_mode"].tolist() == ["mean_pool"]
    assert result.family_extrema["extraction_mode"].tolist() == ["mean_pool"]
