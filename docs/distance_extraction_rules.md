# Distance Extraction Rules

This document defines the distance extraction contract for the current
experiment. Future extraction code should treat this as the behavioral source of
truth.

## Layer Surface

For each prompt, extract one vector per layer according to an explicit
`extraction_mode`.

Required modes:

1. **`mean_pool`**: primary prompt-level geometry surface. Average all
   non-padding token hidden states at each layer.
2. **`last_token`**: decoder-final-position baseline. Extract the vector at the
   final non-padding token at each layer.

Future diagnostic modes may retain full token-by-layer matrices or tokenwise
summaries, but they are not the primary distance/PCA surface until a
sequence-level comparison metric is defined.

For every extraction mode, include every available model state:

1. **Embedding output**: Hugging Face `hidden_states[0]`.
2. **Transformer block outputs**: Hugging Face `hidden_states[1:]`, including the final transformer output.

Optional diagnostic runs may also set `capture_block_components` to record
module-output surfaces for each transformer block:

1. **Attention component output**: the tensor returned by the block attention
   module before the residual stream addition.
2. **MLP component output**: the tensor returned by the block feed-forward/MLP
   module before the residual stream addition.

These component rows are useful for attention-vs-MLP expansion diagnostics, but
they are delta/component surfaces. They are not post-attention or post-MLP
residual-stream states unless a future architecture-specific hook captures those
states directly.

Do not skip the embedding output. The embedding output is part of the analysis because it is the first representation space where the prompt tokens live after token embedding.

Clarification: in Hugging Face causal language models, `hidden_states[-1]` is normally the final transformer hidden state before the language-model head. It is not a post-softmax block. A post-softmax probability vector would require explicitly computing logits, applying softmax over the vocabulary, and analyzing a different probability simplex. That is outside this rule unless a future experiment explicitly adds a logits/probability-space distance surface.

Layer numbering should be stable and explicit:

- `layer_index = 0`: embedding output
- `layer_index = 1..N`: transformer block outputs
- `layer_type`: `embedding`, `transformer`, `attention`, or `mlp`
- `source_hidden_state_index`: original Hugging Face hidden-state index
- `extraction_mode`: `mean_pool`, `last_token`, or a future explicit mode
- `extraction_description`: short human-readable description of the mode

Interpretation policy:

- `mean_pool` is the primary surface for whole-prompt geometry.
- `last_token` is the paper-aligned and decoder-operational baseline.
- claims about prompt-level geometry should be stable under `mean_pool`, or they
  should be explicitly labeled as last-token-only effects.

## Prompt Families And Pair Rules

Prompt metadata determines the pair-selection rule.

### Randomized / Sampled Prompt Families

For prompt families marked as sampled or randomized:

- Sample random prompt pairs according to the family metadata and seed.
- Use the sampled pairs for `mean` and `median`.
- Track `min` and `max` across **all valid unordered pairs** in that family.
- Record the pair identities that achieve the all-pair `min` and `max` at every layer.
- If the prompt metadata sets `pair_summary_policy:
  exact_constrained_all_pairs`, do not build a fixed sampled matching. Use the
  exact constrained `all_family_pairs` set for `mean`, `median`, `min`, and
  `max`.
- `sample_constraint: category_disjoint` and `sample_constraint:
  macro_disjoint` apply to both sampled matchings and exact all-family pair
  enumeration.

This means randomized families have two pair scopes:

- `sampled_pairs`: used for central tendency (`mean`, `median`)
- `all_family_pairs`: used for extrema (`min`, `max`)

For exact random-control pools, only `all_family_pairs` is emitted and that
scope is used for all four statistics.

### Correlated / Designed Prompt Families

For prompt families with designed correlated pairs:

- Use the designed pair manifest from prompt metadata.
- Compute `mean`, `median`, `min`, and `max` across those designed pairs.
- Record the designed pair identities that achieve `min` and `max` at every layer.

Correlated families have one pair scope:

- `designed_pairs`: used for all four statistics

## Distance Metrics

At every layer, compute four distance surfaces.

### 1. Raw L2

For each pair of vectors `x_i`, `x_j`:

```text
raw_l2(i, j) = ||x_i - x_j||_2
```

### 2. Raw Cosine Distance

For each pair of vectors `x_i`, `x_j`:

```text
raw_cosine(i, j) = 1 - cosine_similarity(x_i, x_j)
```

Use the usual cosine denominator. Clamp or guard numerical output to the valid cosine-distance range when needed.

### 3. Centered L2

The user-facing term for this surface is "normalized L2", but the exact operation is mean-centering, not unit normalization.

At each layer, compute the centroid over all analyzed prompt vectors for that layer:

```text
c = mean({x_1, x_2, ..., x_n})
z_i = x_i - c
centered_l2(i, j) = ||z_i - z_j||_2
```

Important consequence: subtracting the same centroid from both vectors does not change pairwise L2 distance:

```text
||(x_i - c) - (x_j - c)||_2 = ||x_i - x_j||_2
```

So `centered_l2` is expected to equal `raw_l2` up to floating-point noise. Keep it anyway because the experiment contract asks for it and it makes the invariance explicit in the output.

### 4. Centered Cosine Distance

The user-facing term for this surface is "normalized cosine", with the same mean-centering rule:

```text
c = mean({x_1, x_2, ..., x_n})
z_i = x_i - c
centered_cosine(i, j) = 1 - cosine_similarity(z_i, z_j)
```

Unlike L2, cosine distance is changed by centering. This surface measures angular separation after removing the layerwise common direction.

## Required Statistics

For every layer, prompt family, pair scope, and metric:

- `mean`
- `median`
- `min`
- `max`
- `min_pair_id`
- `max_pair_id`
- pair count used for each statistic

For randomized families, central tendency and extrema may come from different pair scopes. CSVs must make this explicit rather than mixing scopes silently.

## Required CSV Surfaces

The cleaned extractor should produce machine-readable CSVs with stable, reusable schemas.

### `layerwise_family_distance_summary.csv`

One row per:

- model
- layer
- layer type
- prompt family
- metric
- statistic scope

Required columns:

- `model`
- `extraction_mode`
- `extraction_description`
- `layer_index`
- `layer_type`
- `source_hidden_state_index`
- `pair_group`
- `pair_family`
- `pair_kind`
- `pair_scope`
- `metric`
- `pair_count`
- `mean`
- `median`
- `min`
- `max`
- `min_pair_id`
- `max_pair_id`

### `layerwise_pair_distances_long.csv`

One row per tracked pair, layer, and metric. This should include sampled pairs and designed pairs. All-pair rows for randomized extrema can be omitted if too large, but the extrema pair identities must still be recoverable through a separate extrema CSV.

Required columns:

- `model`
- `extraction_mode`
- `extraction_description`
- `layer_index`
- `layer_type`
- `source_hidden_state_index`
- `pair_group`
- `pair_family`
- `pair_kind`
- `pair_scope`
- `metric`
- `pair_id`
- `sample_idx_a`
- `sample_idx_b`
- `distance`

### `layerwise_family_extrema.csv`

One row per randomized-family all-pair extrema or correlated-family designed-pair extrema.

Required columns:

- `model`
- `extraction_mode`
- `extraction_description`
- `layer_index`
- `layer_type`
- `source_hidden_state_index`
- `pair_group`
- `pair_scope`
- `metric`
- `min_pair_id`
- `min_distance`
- `max_pair_id`
- `max_distance`
- `pair_count`

### `pair_manifest.csv`

One row per pair that is explicitly tracked across layers.

Required columns:

- `pair_id`
- `pair_group`
- `pair_family`
- `pair_kind`
- `pair_scope`
- `sample_idx_a`
- `sample_idx_b`
- `category_a`
- `category_b`
- `prompt_a`
- `prompt_b`

### Expansion-rate derived CSVs

Expansion-rate analysis is derived from `layerwise_pair_distances_long.csv`
rather than recomputing hidden states. Compute pairwise rates first, then
aggregate by family:

```text
expansion_rate(pair, layer) = distance(pair, current_surface) / distance(pair, previous_surface)
log_expansion_rate = log(expansion_rate)
```

Required derived files:

- `layerwise_pair_expansion_rates.csv`
- `layerwise_family_expansion_summary.csv`

Required transition semantics:

- `residual_block`: post-block residual-stream distance divided by the previous
  residual-stream distance.
- `attention_component`: attention module-output distance divided by the
  residual-stream distance entering that block.
- `mlp_component`: MLP module-output distance divided by the residual-stream
  distance entering that block.

## Reproducibility Rules

- Pair sampling must be deterministic under the configured seed.
- Prompt record order must remain aligned with hidden-state rows after filtering.
- The centroid for centered metrics is computed independently at each layer using the final analyzed prompt set for that run.
- The embedding output and final transformer output must both be included unless a CLI option explicitly excludes them and the output records that exclusion.
- `mean_pool` must ignore padding tokens and must include all non-padding prompt
  tokens.
- `last_token` must use the final non-padding token, not the final padded
  position.
- Extraction modes must not be mixed silently in summaries, plots, status files,
  or downstream reports.
- Output CSVs must be sufficient to reproduce plots without re-running model inference.
