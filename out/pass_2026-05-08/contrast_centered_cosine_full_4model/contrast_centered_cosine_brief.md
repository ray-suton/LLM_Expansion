# Contrast-Centered Cosine Probe

4-model contrast-centered pass using the current 512-prompt external suite.

Primary new surface: `contrast_center`, where centered cosine uses the
centroid of both prompt groups being compared. `family_center` is the
old baseline, and `suite_center` uses all prompts in the suite.

## Models

- `gpt2`: `openai-community/gpt2`; prompts=512; layers=13
- `phi4mini`: `microsoft/Phi-4-mini-instruct`; prompts=512; layers=33
- `mistral7b`: `mistralai/Mistral-7B-v0.1`; prompts=512; layers=33
- `gemma3_12b`: `google/gemma-3-12b-pt`; prompts=512; layers=49

## Final-Layer Gaps

| contrast_id                    | center_scope    |   gemma3_12b |    gpt2 |   mistral7b |   phi4mini |
|:-------------------------------|:----------------|-------------:|--------:|------------:|-----------:|
| ag_cross_minus_same            | contrast_center |       0.2190 |  0.1710 |      0.2046 |     0.1325 |
| ag_cross_minus_same            | family_center   |       0.2235 |  0.1672 |      0.2129 |     0.1347 |
| ag_cross_minus_same            | suite_center    |       0.1878 |  0.1271 |      0.1616 |     0.1612 |
| mind_random_minus_same         | contrast_center |       0.2609 |  0.1630 |      0.2572 |     0.2203 |
| mind_random_minus_same         | family_center   |       0.2605 |  0.1687 |      0.2560 |     0.2086 |
| mind_random_minus_same         | suite_center    |       0.2334 |  0.1600 |      0.2448 |     0.1941 |
| simlex_random_minus_correlated | contrast_center |       0.2016 |  0.0583 |      0.2209 |    -0.0300 |
| simlex_random_minus_correlated | family_center   |       0.2003 |  0.0639 |      0.2246 |    -0.0015 |
| simlex_random_minus_correlated | suite_center    |       0.0920 | -0.0049 |      0.1034 |    -0.0399 |
| stsb_low_minus_high            | contrast_center |       0.3081 |  0.2301 |      0.2996 |     0.2542 |
| stsb_low_minus_high            | family_center   |       0.3114 |  0.2189 |      0.3014 |     0.2582 |
| stsb_low_minus_high            | suite_center    |       0.2836 |  0.1424 |      0.2688 |     0.2276 |

## Reading

- `ag_cross_minus_same`: average contrast-centered gap is `0.1818` (positive).
- `mind_random_minus_same`: average contrast-centered gap is `0.2254` (positive).
- `simlex_random_minus_correlated`: average contrast-centered gap is `0.1127` (positive).
- `stsb_low_minus_high`: average contrast-centered gap is `0.2730` (positive).
