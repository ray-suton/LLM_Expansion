import numpy as np
import pandas as pd
import torch

from distance_extraction.expansion import compute_expansion_rate_result
from distance_extraction.hidden_states import find_block_component_modules


def _row(
    *,
    layer_index: int,
    layer_type: str,
    pair_id: str = "pair_0",
    distance: float,
) -> dict[str, object]:
    return {
        "model_slug": "toy",
        "model": "toy-model",
        "extraction_mode": "mean_pool",
        "extraction_description": "mean of non-padding token hidden states",
        "layer_index": layer_index,
        "layer_type": layer_type,
        "source_hidden_state_index": layer_index,
        "pair_group": "toy_family",
        "pair_family": "toy",
        "pair_kind": "designed",
        "pair_scope": "designed_pairs",
        "metric": "centered_cosine",
        "pair_id": pair_id,
        "sample_idx_a": 0,
        "sample_idx_b": 1,
        "distance": distance,
    }


def test_residual_expansion_rates_are_pairwise_before_summary() -> None:
    rows = [
        _row(layer_index=0, layer_type="embedding", pair_id="pair_0", distance=2.0),
        _row(layer_index=1, layer_type="transformer", pair_id="pair_0", distance=3.0),
        _row(layer_index=0, layer_type="embedding", pair_id="pair_1", distance=4.0),
        _row(layer_index=1, layer_type="transformer", pair_id="pair_1", distance=8.0),
    ]

    result = compute_expansion_rate_result(pd.DataFrame(rows))

    pair_rates = result.pair_expansion_rates.sort_values("pair_id")
    assert pair_rates["transition_kind"].tolist() == ["residual_block", "residual_block"]
    assert np.allclose(pair_rates["expansion_rate"].to_numpy(), [1.5, 2.0])

    summary = result.family_expansion_summary.iloc[0]
    assert summary["pair_count"] == 2
    assert summary["expansion_rate_mean"] == 1.75
    assert np.isclose(summary["mean_distance_ratio"], 11.0 / 6.0)


def test_component_expansion_rates_join_to_block_input_residual() -> None:
    rows = [
        _row(layer_index=0, layer_type="embedding", distance=2.0),
        _row(layer_index=1, layer_type="transformer", distance=3.0),
        _row(layer_index=1, layer_type="attention", distance=1.0),
        _row(layer_index=1, layer_type="mlp", distance=4.0),
    ]

    result = compute_expansion_rate_result(pd.DataFrame(rows))
    summary = result.family_expansion_summary.set_index("transition_kind")

    assert summary.loc["residual_block", "expansion_rate_mean"] == 1.5
    assert summary.loc["attention_component", "expansion_rate_mean"] == 0.5
    assert summary.loc["mlp_component", "expansion_rate_mean"] == 2.0


class _ToyBlock(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = torch.nn.Linear(2, 2)
        self.mlp = torch.nn.Linear(2, 2)


class _ToyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([_ToyBlock(), _ToyBlock()])


def test_block_component_discovery_supports_common_decoder_names() -> None:
    modules = find_block_component_modules(_ToyModel())

    assert [(module.block_index, module.component) for module in modules] == [
        (1, "attention"),
        (1, "mlp"),
        (2, "attention"),
        (2, "mlp"),
    ]
