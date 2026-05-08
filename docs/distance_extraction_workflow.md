# Distance Extraction Workflow

This document is the code-structure companion to
`docs/distance_extraction_rules.md`. The rules document defines behavior; this
document defines the active repo workflow and module boundaries.

## Active Entry Points

- `scripts/run_distance_extraction_pass.py` is the batch entry point for the
  family-representative model pass.
- `python -m distance_extraction.cli` is the per-model entry point.
- `scripts/visualize_distance_spaces.py` is the qualitative representation-space entry
  point for early/mid/final hidden-state PCA figures.
- `legacy/distance_expansion_repro.py`, `legacy/run_all_available_layerwise_pairdist.py`, and
  `legacy/plot_full_result_overview.py` are legacy surfaces from the previous output
  contract. They remain in the repo for reference and compatibility, but they
  are not the source of truth for the next pass.

## Package Structure

```text
distance_extraction/
  __init__.py       lightweight public imports only
  config.py         dataclasses, metric names, pair-scope names
  prompts.py        prompt loading, metadata preservation, deterministic subsampling
  hidden_states.py  Hugging Face model loading and extraction-mode hidden-state pooling
  pairs.py          designed, sampled, and all-family pair manifest construction
  metrics.py        raw and centered distance kernels plus pair summaries
  analysis.py       layerwise dataframe construction without file writes
  expansion.py      derived pairwise and family-level expansion-rate summaries
  outputs.py        CSV, README, and per-family plot writers
  cli.py            per-model command-line orchestration
```

## Output Contract

Each successful model run writes to:

```text
out/pass_<date>/<model_slug>_<run_label>/
```

Required files:

```text
README_results.txt
layerwise_family_distance_summary.csv
layerwise_pair_distances_long.csv
layerwise_family_extrema.csv
pair_manifest.csv
plots/<pair_group>_<metric>_four_stats.png
```

Optional block-component runs add `attention` and `mlp` rows to the same CSV
schemas when `--capture_block_components` is passed. These rows are attention
and MLP module-output delta surfaces; they are not post-residual sublayer
states.

The batch runner also writes:

```text
out/pass_<date>/distance_extraction_status_<date>.json
```

New runs must record `extraction_mode` in CSVs, status files, README outputs,
and visualization manifests. Existing retained runs should be treated as
`last_token` runs even when that column is absent.

Recommended next output roots:

```text
out/pass_<date>/external_simlex_full_model_distance_mean_pool/
out/pass_<date>/external_simlex_full_model_distance_last_token/
out/pass_<date>/external_simlex_full_model_pca_mean_pool/
out/pass_<date>/external_simlex_full_model_pca_last_token/
```

## Extraction Modes

The active workflow supports explicit extraction modes:

- `mean_pool`: average non-padding token hidden states at each layer. This is
  the primary whole-prompt geometry surface.
- `last_token`: use the final non-padding token hidden state at each layer. This
  is the decoder-final-position and paper-aligned baseline.

Mode comparison is part of the research contract. A finding stable across both
modes is stronger evidence for prompt-level geometry. A finding present only in
`last_token` should be labeled as final-position geometry. A finding present
only in `mean_pool` should be labeled as distributed prompt-level signal.

## Representation-Space Visualizations

The qualitative visualization runner writes to:

```text
out/pass_<date>/space_visualizations/
```

Required files for a full retained-model visualization pass:

```text
space_visualization_manifest.csv
space_visualization_summary.json
<model_slug>/<pair_group>_layers_<early>-<mid>-<final>_pca.png
<model_slug>/<model_slug>_family_space_grid_layers_<early>-<mid>-<final>.png
```

By default, `scripts/visualize_distance_spaces.py` uses `--pca_scope shared_layers`.
This fits one PCA basis over the selected early/mid/final transformer layers for
each model/family and shares axis limits across those panels. Use this default
for cross-layer expansion comparisons.

For first-layer geometry checks, use `--pca_scope per_layer`. This fits one PCA
basis per selected layer and uses local axis limits per panel so layer 1 is not
visually compressed by later-layer variance. Per-layer outputs use suffixed
filenames:

```text
<model_slug>/<pair_group>_layers_<early>-<mid>-<final>_per_layer_pca.png
<model_slug>/<model_slug>_family_space_grid_layers_<early>-<mid>-<final>_per_layer.png
```

The manifest records `pca_scope` and `pca_explained_by_layer`; downstream
interpretation should not mix `shared_layers` and `per_layer` figures.

Layer `0` can be included with `--include_embedding_layer`. Exact layer
selection is available through `--layer_ids`, which takes a comma-separated list
such as `0,1,6,8,10,11,12`. When `--layer_ids` is supplied, it overrides the
default early/mid/final policy. This is the current path for GPT-2 dense-layer
diagnostics; larger models should use `--include_embedding_layer` with the
default early/mid/final transformer policy unless a specific denser layer plan
is justified.

With `last_token`, layer `0` is the embedding of the final analyzed token. It is
a useful anchor-token baseline, but it is not a contextual whole-prompt
representation. With `mean_pool`, layer `0` is the mean of the non-padding input
token embeddings and transformer layers are mean-pooled contextual token states.

## Metrics

The current contract computes four metric surfaces:

- `raw_l2`
- `raw_cosine`
- `centered_l2`
- `centered_cosine`

The centered metrics subtract the per-layer centroid for the current prompt
family before each pair surface is summarized. `centered_l2` is expected to
equal `raw_l2` up to floating-point noise; it is kept as an explicit invariance
check.

## Pair Scopes

The output dataframes preserve the pair scope rather than blending statistics:

- `designed_pairs`: fixed prompt-file pairs; used for mean, median, min, and max.
- `sampled_pairs`: deterministic runtime matching; used for randomized-family
  mean and median.
- `all_family_pairs`: all valid unordered sampled-family pairs; used for
  randomized-family min and max.

Prompt records with `sample_constraint: category_disjoint` must be sampled into
non-overlapping pairs whose categories differ.
Prompt records with `pair_summary_policy: exact_constrained_all_pairs` skip the
fixed sampled matching and use constrained `all_family_pairs` for mean, median,
min, and max. This is the active policy for the external
`mind_news_random_64_category` and `word_random` controls.

## Verification Surface

The minimum local verification before treating the workflow as runnable is:

```bash
python3 -B -c "from pathlib import Path; files=['scripts/run_distance_extraction_pass.py', *map(str, sorted(Path('distance_extraction').glob('*.py')))]; [compile(Path(f).read_text(encoding='utf-8'), f, 'exec') for f in files]; print('syntax_ok')"
python3 -B -c "from distance_extraction.prompts import load_prompt_records; from distance_extraction.pairs import build_pair_manifests; records=load_prompt_records('prompt_suites/synthetic_prompt_suite_320.jsonl'); manifests=build_pair_manifests(records, 0); print(len(records)); print(manifests.tracked.groupby(['pair_group','pair_scope']).size().to_dict()); print({k: len(v) for k,v in manifests.all_family.items()})"
```

An actual model pass still requires an initialized environment, Hugging Face
model access, and enough CPU/GPU memory for the selected checkpoint.

Extraction-mode smoke tests:

```bash
./.venv/bin/python -m pytest tests/test_extraction_modes.py
```

Expansion-rate extraction from existing distance outputs:

```bash
./.venv/bin/python scripts/extract_expansion_rates.py \
  --distance_roots out/pass_2026-04-29/external_agnews_random64_full_model_distance_mean_pool \
                   out/pass_2026-04-29/external_agnews_random64_full_model_distance_last_token \
  --metrics centered_cosine \
  --min_previous_distance 1e-4 \
  --out_dir out/pass_<date>/expansion_rates_agnews_random64
```

Use `--exclude_models` or `--models` to make the selected model set explicit.

Sub-block expansion diagnostics require a fresh extraction pass with component
hooks:

```bash
./.venv/bin/python scripts/run_distance_extraction_pass.py \
  --prompts prompt_suites/external_prompt_suite_stsb_agnews_words_512.jsonl \
  --out_root out/pass_<date>/external_agnews_random64_component_distance_mean_pool \
  --run_label distance_512_components \
  --extraction_mode mean_pool \
  --capture_block_components
```
