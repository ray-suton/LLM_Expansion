# MIND Same vs Random Centered L2 Summary

Source: April 29 pair-distance CSVs. This uses recorded `centered_l2` distances directly, without unit normalization after centering.

Max absolute difference between recorded `raw_l2` and `centered_l2` means across checked rows: `7.629394531e-06`. This is expected because subtracting the same centroid from both vectors does not change pairwise Euclidean distance.

## mean_pool

| pair group | centered L2 layer 0 | centered L2 final | centered L2 final/layer0 | raw L2 layer 0 | raw L2 final |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mind_news_same_category` | 3.4552 | 59.3685 | 17.1822 | 3.4552 | 59.3685 |
| `mind_news_random_64_category` | 3.7333 | 68.5107 | 18.3511 | 3.7333 | 68.5107 |

- Final centered L2 random-minus-same gap: `9.1422`

## last_token

| pair group | centered L2 layer 0 | centered L2 final | centered L2 final/layer0 | raw L2 layer 0 | raw L2 final |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mind_news_same_category` | 9.7927 | 128.8544 | 13.1582 | 9.7927 | 128.8544 |
| `mind_news_random_64_category` | 10.7559 | 141.3812 | 13.1445 | 10.7559 | 141.3812 |

- Final centered L2 random-minus-same gap: `12.5269`

## Interpretation

- Centering alone does not change pairwise L2 distances. Therefore centered L2 and raw L2 are the same pairwise distance up to floating-point noise.
- These files do not contain individual hidden states or individual vector norms. They contain pairwise distances.
- From these artifacts we can report pairwise raw/centered L2 distances, but not per-prompt raw norm `||h_i||` or centered norm `||h_i - c||`.
