# Reproducibility Package

This package is a clean GitHub-uploadable snapshot for the accepted ICML 2026 Mechanistic Interpretability Workshop paper, **Metric Choice Determines Semantic Geometry in LLM Hidden States: A Measurement Study of Hidden-State Geometry** (prompt-distance geometry).

## Included

- `distance_extraction/`: reusable extraction and metric code.
- `scripts/`: active prompt-building, extraction, plotting, and packaging scripts.
- `prompt_suites/`: generated JSONL prompt suites used by the experiments.
- `docs/`: workflow and metric/pairing documentation.
- `tests/`: lightweight regression tests.
- `out/`: selected compact result summaries, manifests, README files, and plots for the paper-facing runs.
- `results/derived/`: compact CSVs derived from omitted raw pairwise CSVs.
- `paper_scripts/generate_*.py` and `paper_scripts/figures/`: figure-generation scripts and generated graph assets.
- `graphs/inspect_graphs/`: generated inspection graph pack.

## Excluded

- Paper drafts and manuscript files such as `paper_scripts/main.tex` and `paper_scripts/*.md`.
- Progress files, meeting notes, logs, `.omx/`, `.git/`, caches, and virtual environments.
- Oversized raw per-pair CSVs such as `layerwise_pair_distances_long.csv` and `layerwise_pair_expansion_rates.csv`.

The omitted raw pairwise CSVs are reproducible from the prompt suites and extraction scripts. Compact derived summaries are included under `results/derived/` for paper figure/table auditing without GitHub-hostile file sizes.

## Basic Setup

```bash
bash init.sh
./.venv/bin/python -m pytest tests
```

Regenerate the current external prompt suite:

```bash
./.venv/bin/python scripts/build_stsb_agnews_prompt_corpus.py --seed 0
```

Run a current full distance pass:

```bash
./.venv/bin/python scripts/run_distance_extraction_pass.py \
  --prompts prompt_suites/external_prompt_suite_stsb_agnews_words_512.jsonl \
  --out_root out/pass_<date>/external_agnews_random64_full_model_distance_mean_pool \
  --run_label distance_512 \
  --extraction_mode mean_pool
```

Run the full four-model contrast-centered cosine policy:

```bash
./.venv/bin/python scripts/run_contrast_centered_cosine_probe.py \
  --prompts prompt_suites/external_prompt_suite_stsb_agnews_words_512.jsonl \
  --out_dir out/pass_2026-05-08/contrast_centered_cosine_full_4model \
  --models gpt2 phi4mini mistral7b gemma3_12b \
  --extraction_mode mean_pool
```

The checked-in full-policy outputs are:

```text
out/pass_2026-05-08/contrast_centered_cosine_full_4model/
results/derived/contrast_centered_cosine_final_layer_gaps_full_4model.csv
results/derived/contrast_centered_cosine_layerwise_summary_full_4model.csv
paper_scripts/figures/main_fig2_centered_cosine_results.png
paper_scripts/figures/appendix/appendix_centered_cosine_comparisons.png
```
