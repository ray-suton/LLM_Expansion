# All-Metric Expansion-Rate Brief

## Run

- Distance root:
  `out/pass_2026-05-04/external_agnews_random64_component_distance_mean_pool_all_metrics/`
- Expansion root:
  `out/pass_2026-05-04/expansion_rates_agnews_random64_components_mean_pool_all_metrics/`
- Representation: `mean_pool`
- Metrics: `raw_l2`, `raw_cosine`, `centered_l2`, `centered_cosine`
- Models: `gpt2`, `phi4mini`, `mistral7b`, `gemma3_12b`
- Models are restricted to the retained four-model evidence set.

`centered_l2` is an invariance check for `raw_l2`; the maximum absolute
family-summary statistic difference observed here is `5.08391e-07`.

## AG News Random Cloud

Geometric expansion rates, pairwise before aggregation:

| model | metric | residual geo-rate | attention geo-rate | MLP geo-rate |
| --- | --- | ---: | ---: | ---: |
| `gpt2` | `raw_l2` | 1.3018 | 0.4011 | 0.4131 |
| `gpt2` | `raw_cosine` | 0.8137 | 9.5726 | 4.0670 |
| `gpt2` | `centered_cosine` | 0.9946 | 1.0453 | 1.0019 |
| `phi4mini` | `raw_l2` | 1.0684 | 0.1698 | 0.2800 |
| `phi4mini` | `raw_cosine` | 1.0467 | 13.7762 | 11.8598 |
| `phi4mini` | `centered_cosine` | 1.0003 | 1.3287 | 1.2568 |
| `mistral7b` | `raw_l2` | 1.3138 | 0.1958 | 0.3290 |
| `mistral7b` | `raw_cosine` | 1.0080 | 7.5089 | 5.6064 |
| `mistral7b` | `centered_cosine` | 0.9995 | 1.2099 | 1.1307 |
| `gemma3_12b` | `raw_l2` | 1.0367 | 0.0048 | 0.0012 |
| `gemma3_12b` | `raw_cosine` | 1.0170 | 10.7153 | 14.2552 |
| `gemma3_12b` | `centered_cosine` | 0.9998 | 1.2008 | 1.1336 |

## Interpretation

- `centered_cosine` is the cleanest semantic/angular geometry surface for the
  current prompt-family claim. It shows near-neutral net residual-stream
  expansion on the AG News random cloud.
- `raw_l2` asks whether Euclidean pairwise residual differences grow in norm.
  It shows residual-stream scale expansion, while component outputs are smaller
  in raw Euclidean scale than the residual stream entering the block.
- `raw_cosine` asks whether raw directions separate without layer-centering.
  Component-output ratios are large because incoming raw residual cosine
  distances can be small, so this surface is useful but denominator-sensitive.

## Verification

- all four model statuses are `ok`
- pair expansion rows: `6,999,552`
- family summary rows: `13,392`
- transition kinds: `residual_block`, `attention_component`, `mlp_component`
- metric labels: `raw_l2`, `raw_cosine`, `centered_l2`, `centered_cosine`
