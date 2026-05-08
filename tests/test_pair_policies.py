import numpy as np
import pandas as pd

from distance_extraction.analysis import run_layerwise_distance_analysis
from distance_extraction.config import LayerInfo
from distance_extraction.hidden_states import EncodedPromptSet
from distance_extraction.pairs import build_pair_manifests
from distance_extraction.prompts import PromptRecord
from distance_extraction.prompts import load_prompt_records


def _record(sample_idx: int, category: str) -> PromptRecord:
    return PromptRecord(
        sample_idx=sample_idx,
        text=f"prompt {sample_idx}",
        metadata={
            "pair_group": "random_control",
            "pair_family": "toy",
            "pair_kind": "random",
            "pair_selection": "sampled",
            "sample_constraint": "category_disjoint",
            "pair_summary_policy": "exact_constrained_all_pairs",
            "category": category,
        },
    )


def test_exact_constrained_all_pair_policy_skips_fixed_sampled_matching() -> None:
    records = [_record(0, "a"), _record(1, "a"), _record(2, "b"), _record(3, "c")]

    manifests = build_pair_manifests(records, seed=0)
    exact_pairs = manifests.all_family["random_control"]

    assert manifests.tracked.empty
    assert len(exact_pairs) == 5
    assert not (exact_pairs["category_a"] == exact_pairs["category_b"]).any()
    assert set(exact_pairs["pair_summary_policy"]) == {"exact_constrained_all_pairs"}


def test_exact_constrained_all_pair_policy_drives_summary_and_long_rows() -> None:
    records = [_record(0, "a"), _record(1, "a"), _record(2, "b"), _record(3, "c")]
    manifests = build_pair_manifests(records, seed=0)
    encoded = EncodedPromptSet(
        records=records,
        lengths=np.array([1, 1, 1, 1], dtype=np.int32),
        layer_states=[np.array([[0.0], [1.0], [3.0], [6.0]], dtype=np.float32)],
        layer_infos=[LayerInfo(layer_index=0, layer_type="embedding", source_hidden_state_index=0)],
        extraction_mode="mean_pool",
        extraction_description="mean of non-padding token hidden states",
    )

    result = run_layerwise_distance_analysis(
        model="toy-model",
        encoded=encoded,
        pair_manifests=manifests,
        metrics=("raw_l2",),
    )

    summary = result.family_summary.iloc[0]
    assert summary["pair_scope"] == "all_family_pairs"
    assert summary["pair_count"] == 5
    assert pd.notna(summary["mean"])
    assert pd.notna(summary["median"])
    assert len(result.pair_distances_long) == 5
    assert len(result.pair_manifest) == 5


def test_current_external_random_controls_use_exact_constrained_pairs() -> None:
    records = load_prompt_records("prompt_suites/external_prompt_suite_stsb_agnews_words_512.jsonl")
    manifests = build_pair_manifests(records, seed=0)

    mind = manifests.all_family["mind_news_random_64_category"]
    ag_random = manifests.all_family["ag_news_random_64_stratified"]
    word = manifests.all_family["word_random"]
    mind_same = manifests.tracked[manifests.tracked["pair_group"] == "mind_news_same_category"]

    ag_random_records = [
        record for record in records if record.metadata.get("pair_group") == "ag_news_random_64_stratified"
    ]
    mind_records = [record for record in records if record.metadata.get("pair_group") == "mind_news_random_64_category"]
    mind_same_records = [record for record in records if record.metadata.get("pair_group") == "mind_news_same_category"]
    ag_random_categories = {record.metadata.get("category") for record in ag_random_records}
    ag_random_counts = {
        category: sum(1 for record in ag_random_records if record.metadata.get("category") == category)
        for category in ag_random_categories
    }
    ag_random_within = ag_random[ag_random["category_a"] == ag_random["category_b"]]
    ag_random_cross = ag_random[ag_random["category_a"] != ag_random["category_b"]]

    assert len(ag_random_records) == 64
    assert len(mind_records) == 64
    assert len(mind_same_records) == 64
    assert len(ag_random_categories) == 4
    assert set(ag_random_counts.values()) == {16}
    assert len({record.metadata.get("category") for record in mind_records}) == 64
    assert len({record.metadata.get("category") for record in mind_same_records}) == 32
    assert len(mind_same) == 32
    assert len(ag_random) == 2016
    assert len(ag_random_within) == 480
    assert len(ag_random_cross) == 1536
    assert len(mind) == 2016
    assert len(word) == 496
    assert (mind_same["category_a"] == mind_same["category_b"]).all()
    assert not (ag_random["category_a"].isna()).any()
    assert not (mind["category_a"] == mind["category_b"]).any()
    assert not (word["category_a"] == word["category_b"]).any()
