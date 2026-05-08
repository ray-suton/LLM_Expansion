# Expansion Rate Outputs

Expansion is computed pairwise before family aggregation.

Definitions:

- `residual_block`: current post-block residual-stream distance divided by previous residual-stream distance.
- `attention_component`: attention module-output distance divided by the residual-stream distance entering that block.
- `mlp_component`: MLP module-output distance divided by the residual-stream distance entering that block.
- `log_expansion_rate`: natural log of `expansion_rate`; positive means expansion and negative means contraction.
- Pair transitions with previous distance <= `0.0001` keep their raw distances but get `NaN` expansion rates.

Important caveat: attention and MLP rows are component-delta surfaces captured from module outputs. They are not post-residual sublayer states.

Inputs:

- `out/pass_2026-05-04/external_agnews_random64_component_distance_mean_pool_all_metrics/gemma3_12b_distance_512_components`
- `out/pass_2026-05-04/external_agnews_random64_component_distance_mean_pool_all_metrics/gpt2_distance_512_components`
- `out/pass_2026-05-04/external_agnews_random64_component_distance_mean_pool_all_metrics/mistral7b_distance_512_components`
- `out/pass_2026-05-04/external_agnews_random64_component_distance_mean_pool_all_metrics/phi4mini_distance_512_components`

Metrics filter: `all`
Excluded model slugs: `[]`
Pair expansion rows: `6999552`
Family summary rows: `13392`

Files:

- `layerwise_pair_expansion_rates.csv`
- `layerwise_family_expansion_summary.csv`
- `manifest.json`
