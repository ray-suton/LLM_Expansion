# All-Model Meaningful vs Unigram-Random Norm Growth Results

Run: 4-model set (`gpt2`, `phi4mini`, `mistral7b`, `gemma3_12b`), `mean_pool`, 32 meaningful MIND prompts and 32 length-matched unigram-random prompts.

Definitions:

- raw norm: `||h_i||`
- family-centered norm/radius: `||h_i - c_family||`; each prompt family uses its own layerwise centroid.
- two-family/global-centered norm: `||h_i - c_all||`; the centroid is computed over both included prompt families together.

Caution: growth ratios are not directly comparable across architectures because layer-0 scales differ sharply. Use per-model direction and final family gaps as the main comparison.

## Per-model layer-0 to final results

### Raw vector norm

| model | family | layer 0 | final | final/layer0 |
| --- | --- | --- | --- | --- |
| `gpt2` | `mind_meaningful_32` | 3.7323 | 219.5096 | 58.8143 |
| `gpt2` | `mind_unigram_random_32` | 3.7425 | 231.3526 | 61.8182 |
| `phi4mini` | `mind_meaningful_32` | 10.4545 | 43.6203 | 4.1724 |
| `phi4mini` | `mind_unigram_random_32` | 10.5414 | 50.8859 | 4.8273 |
| `mistral7b` | `mind_meaningful_32` | 0.0336 | 187.4329 | 5576.8251 |
| `mistral7b` | `mind_unigram_random_32` | 0.0335 | 274.5916 | 8199.8446 |
| `gemma3_12b` | `mind_meaningful_32` | 20.8006 | 80.2487 | 3.8580 |
| `gemma3_12b` | `mind_unigram_random_32` | 20.4820 | 85.7830 | 4.1882 |

### Family-centered norm

| model | family | layer 0 | final | final/layer0 |
| --- | --- | --- | --- | --- |
| `gpt2` | `mind_meaningful_32` | 0.9652 | 16.0611 | 16.6406 |
| `gpt2` | `mind_unigram_random_32` | 0.8893 | 10.4472 | 11.7474 |
| `phi4mini` | `mind_meaningful_32` | 1.2861 | 9.8860 | 7.6870 |
| `phi4mini` | `mind_unigram_random_32` | 0.9848 | 5.7772 | 5.8662 |
| `mistral7b` | `mind_meaningful_32` | 0.0208 | 132.7804 | 6371.3409 |
| `mistral7b` | `mind_unigram_random_32` | 0.0189 | 73.5405 | 3882.3417 |
| `gemma3_12b` | `mind_meaningful_32` | 8.8097 | 53.2726 | 6.0471 |
| `gemma3_12b` | `mind_unigram_random_32` | 7.9405 | 32.6476 | 4.1115 |

### Two-family/global-centered norm

| model | family | layer 0 | final | final/layer0 |
| --- | --- | --- | --- | --- |
| `gpt2` | `mind_meaningful_32` | 0.9715 | 22.2549 | 22.9078 |
| `gpt2` | `mind_unigram_random_32` | 0.9045 | 18.9942 | 20.9997 |
| `phi4mini` | `mind_meaningful_32` | 1.4287 | 14.4846 | 10.1383 |
| `phi4mini` | `mind_unigram_random_32` | 1.2121 | 12.1376 | 10.0135 |
| `mistral7b` | `mind_meaningful_32` | 0.0216 | 166.9844 | 7739.3046 |
| `mistral7b` | `mind_unigram_random_32` | 0.0198 | 126.0826 | 6371.4605 |
| `gemma3_12b` | `mind_meaningful_32` | 9.2777 | 59.9643 | 6.4633 |
| `gemma3_12b` | `mind_unigram_random_32` | 8.5052 | 42.7482 | 5.0261 |

## Median growth across models

| family | raw norm growth | family-centered norm growth | global-centered norm growth |
| --- | --- | --- | --- |
| `mind_meaningful_32` | 31.4933 | 12.1638 | 16.5231 |
| `mind_unigram_random_32` | 33.3227 | 8.8068 | 15.5066 |

## Final unigram-random minus meaningful gaps by model

| model | raw norm gap | family-centered norm gap | global-centered norm gap |
| --- | --- | --- | --- |
| `gpt2` | 11.8430 | -5.6140 | -3.2607 |
| `phi4mini` | 7.2656 | -4.1088 | -2.3470 |
| `mistral7b` | 87.1588 | -59.2399 | -40.9018 |
| `gemma3_12b` | 5.5342 | -20.6250 | -17.2161 |

## Interpretation

- Raw vector norms grow strongly from layer 0 to final layer in both `mind_meaningful_32` and `mind_unigram_random_32` for all 4 models.
- Final raw norm is higher for `mind_unigram_random_32` in 4/4 models.
- Final family-centered radius is higher for `mind_unigram_random_32` in 0/4 models.
- Final global-centered radius is higher for `mind_unigram_random_32` in 0/4 models.
- Therefore raw norm growth remains a broad representation dynamic, not semantic evidence by itself.
- The family-centered radius is the cleaner within-family diagnostic because each condition is measured relative to its own prompt-family centroid.
