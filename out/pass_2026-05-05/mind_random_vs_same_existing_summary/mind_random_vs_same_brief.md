# MIND Same vs Random Existing-Control Summary

Source: April 29 full 512-prompt outputs. Centered-normalized L2 is computed per pair as `sqrt(2 * centered_cosine_distance)`, equivalent to L2 distance after family centering and unit normalization.

## mean_pool

| pair group | raw L2 layer 0 | raw L2 final | raw L2 final/layer0 | centered-normalized L2 layer 0 | centered-normalized L2 final | centered-normalized final/layer0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mind_news_same_category` | 3.4552 | 59.3685 | 17.1822 | 1.3460 | 1.2742 | 0.9467 |
| `mind_news_random_64_category` | 3.7333 | 68.5107 | 18.3511 | 1.4009 | 1.4054 | 1.0033 |

- Final raw L2 random-minus-same gap: `9.1422`
- Final centered-normalized L2 random-minus-same gap: `0.1312`

## last_token

| pair group | raw L2 layer 0 | raw L2 final | raw L2 final/layer0 | centered-normalized L2 layer 0 | centered-normalized L2 final | centered-normalized final/layer0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mind_news_same_category` | 9.7927 | 128.8544 | 13.1582 | 0.9932 | 1.2962 | 1.3051 |
| `mind_news_random_64_category` | 10.7559 | 141.3812 | 13.1445 | 1.0886 | 1.3945 | 1.2810 |

- Final raw L2 random-minus-same gap: `12.5269`
- Final centered-normalized L2 random-minus-same gap: `0.0983`

## Interpretation

- Raw L2 expands strongly for both MIND same-category and MIND random-category pairs, so raw expansion alone is not semantic evidence.
- Centered-normalized L2 is a monotonic transform of centered cosine at the pair level. It asks the same angular question in Euclidean form after centering and unit normalization.
- The centered-normalized L2 final gap stays positive: random cross-category pairs are farther than same-category pairs after centering and normalization.
- This supports the paper structure: first show generic expansion, then show controlled centered/angular separation.
