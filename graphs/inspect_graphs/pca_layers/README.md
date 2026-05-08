# PCA Layer Snapshots

Retained-model PCA views for the current 512-prompt suite.

- Prompt suite: `prompt_suites/external_prompt_suite_stsb_agnews_words_512.jsonl`
- Each layer panel uses its own PCA plane so family structure inside that layer is readable.
- Point transform: layer-centered, row-normalized vectors matching centered-cosine geometry.
- Selected layers are embedding layer `0`, early transformer, middle transformer, and final transformer.
- Folders are organized by model. Each model folder contains one all-family overview and one PNG per prompt family.
- Points are prompts; colors are prompt families in the overview and single-family points in family files.

Generated model folders:

- `gemma3_12b/`: 10 PCA figures
- `phi4mini/`: 10 PCA figures
