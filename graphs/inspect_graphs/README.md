# Inspect Graphs

Pairwise raw family behavior across layers for the 512-prompt AG News random-cloud run.

AG News random-cloud mean calculation:

- `AG random all`: arithmetic mean over all unordered pairs among the 64 stratified AG News prompts, so `C(64,2)=2016` centered-cosine distances per layer.
- `AG random within label`: same pair manifest restricted to shared AG News labels, `480` pairs per layer.
- `AG random between label`: same pair manifest restricted to different AG News labels, `1536` pairs per layer.
- Centered cosine is computed after centering this family by the `ag_news_random_64_stratified` cloud centroid.
- The random-cloud split plot compares the within-label and between-label subsets only against the random cloud's own all-pairs baseline. It intentionally does not overlay designed AG same/cross pairs, because those are centered by their own family centroids.

Folder layout:

- `mean-pool/<model>/...`: mean-pool extraction.
- `last-token/<model>/...`: last-token extraction.

Each model folder contains these raw centered-cosine family comparisons:

- `stsb_high_vs_low.png`: STS-B high, STS-B low
- `ag_same_vs_cross.png`: AG same, AG cross
- `ag_main_groups_random64.png`: AG same, AG cross, AG random 64
- `word_correlated_vs_random.png`: Word corr, Word random
- `mind_same_vs_random_article.png`: MIND same article, MIND random article
- `ag_random64_within_between.png`: AG random all, AG random within label, AG random between label, plus gaps against AG random all

PCA layer snapshots:

- `pca_layers/`: model-foldered PCA views with one all-family overview and one file per prompt family at embedding, early, middle, and late layers.

- `pca_layers/gemma3_12b/`: 10 figures, big model, layers `0,1,24,48`
- `pca_layers/phi4mini/`: 10 figures, mid model, layers `0,1,16,32`


Generated files:

- `mean-pool/gpt2/stsb_high_vs_low.png`
- `mean-pool/gpt2/ag_same_vs_cross.png`
- `mean-pool/gpt2/ag_main_groups_random64.png`
- `mean-pool/gpt2/word_correlated_vs_random.png`
- `mean-pool/gpt2/mind_same_vs_random_article.png`
- `mean-pool/phi4mini/stsb_high_vs_low.png`
- `mean-pool/phi4mini/ag_same_vs_cross.png`
- `mean-pool/phi4mini/ag_main_groups_random64.png`
- `mean-pool/phi4mini/word_correlated_vs_random.png`
- `mean-pool/phi4mini/mind_same_vs_random_article.png`
- `mean-pool/mistral7b/stsb_high_vs_low.png`
- `mean-pool/mistral7b/ag_same_vs_cross.png`
- `mean-pool/mistral7b/ag_main_groups_random64.png`
- `mean-pool/mistral7b/word_correlated_vs_random.png`
- `mean-pool/mistral7b/mind_same_vs_random_article.png`
- `mean-pool/gemma3_12b/stsb_high_vs_low.png`
- `mean-pool/gemma3_12b/ag_same_vs_cross.png`
- `mean-pool/gemma3_12b/ag_main_groups_random64.png`
- `mean-pool/gemma3_12b/word_correlated_vs_random.png`
- `mean-pool/gemma3_12b/mind_same_vs_random_article.png`
- `mean-pool/gpt2/ag_random64_within_between.png`
- `mean-pool/phi4mini/ag_random64_within_between.png`
- `mean-pool/mistral7b/ag_random64_within_between.png`
- `mean-pool/gemma3_12b/ag_random64_within_between.png`
- `last-token/gpt2/stsb_high_vs_low.png`
- `last-token/gpt2/ag_same_vs_cross.png`
- `last-token/gpt2/ag_main_groups_random64.png`
- `last-token/gpt2/word_correlated_vs_random.png`
- `last-token/gpt2/mind_same_vs_random_article.png`
- `last-token/phi4mini/stsb_high_vs_low.png`
- `last-token/phi4mini/ag_same_vs_cross.png`
- `last-token/phi4mini/ag_main_groups_random64.png`
- `last-token/phi4mini/word_correlated_vs_random.png`
- `last-token/phi4mini/mind_same_vs_random_article.png`
- `last-token/mistral7b/stsb_high_vs_low.png`
- `last-token/mistral7b/ag_same_vs_cross.png`
- `last-token/mistral7b/ag_main_groups_random64.png`
- `last-token/mistral7b/word_correlated_vs_random.png`
- `last-token/mistral7b/mind_same_vs_random_article.png`
- `last-token/gemma3_12b/stsb_high_vs_low.png`
- `last-token/gemma3_12b/ag_same_vs_cross.png`
- `last-token/gemma3_12b/ag_main_groups_random64.png`
- `last-token/gemma3_12b/word_correlated_vs_random.png`
- `last-token/gemma3_12b/mind_same_vs_random_article.png`
- `last-token/gpt2/ag_random64_within_between.png`
- `last-token/phi4mini/ag_random64_within_between.png`
- `last-token/mistral7b/ag_random64_within_between.png`
- `last-token/gemma3_12b/ag_random64_within_between.png`
