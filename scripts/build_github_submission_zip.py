#!/usr/bin/env python3
"""Build a clean GitHub submission zip for the prompt-distance project.

The package is intentionally not a workspace dump. It keeps the reusable code,
prompt suites, graph assets, and compact result summaries needed for paper
reproducibility, while excluding paper drafts, progress files, logs, caches,
virtualenvs, and oversized raw pairwise CSVs.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean


REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_NAME = "prompt-distance-geometry-github"

RESULT_ROOTS = [
    Path("out/pass_2026-04-29/external_agnews_random64_full_model_distance_mean_pool"),
    Path("out/pass_2026-04-29/external_agnews_random64_full_model_distance_last_token"),
    Path("out/pass_2026-05-05/mind_meaningful_vs_unigram_random_all_models"),
    Path("out/pass_2026-05-05/mind_random_vs_same_existing_summary"),
    Path("out/pass_2026-05-04/expansion_rates_agnews_random64_components_mean_pool_all_metrics"),
    Path("out/pass_2026-05-08/contrast_centered_cosine_full_4model"),
]

TOP_LEVEL_FILES = [
    Path("README.md"),
    Path(".gitignore"),
    Path("init.sh"),
]

TOP_LEVEL_DIRS = [
    Path("distance_extraction"),
    Path("docs"),
    Path("prompt_suites"),
    Path("tests"),
]

PAPER_SCRIPT_FILES = [
    Path("paper_scripts/generate_intro_schematic.py"),
    Path("paper_scripts/generate_result_figures.py"),
    Path("paper_scripts/generate_appendix_figures.py"),
]

CODE_SUFFIXES = {".py", ".md", ".json", ".jsonl", ".txt", ".sh"}
RESULT_SUFFIXES = {".csv", ".json", ".txt", ".md", ".png", ".pdf"}
GRAPH_SUFFIXES = {".csv", ".json", ".md", ".png", ".pdf"}

EXCLUDED_DIR_NAMES = {
    ".git",
    ".omx",
    ".pytest_cache",
    ".venv",
    "__pycache__",
}

EXCLUDED_RESULT_NAMES = {
    "layerwise_pair_distances_long.csv",
    "layerwise_pair_expansion_rates.csv",
    "professor_norm_growth_update.md",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / f"{PACKAGE_NAME}-{datetime.now().strftime('%Y%m%d')}.zip",
        help="Zip path to write.",
    )
    return parser.parse_args()


def should_skip_dir(path: Path) -> bool:
    return any(part in EXCLUDED_DIR_NAMES for part in path.parts)


def copy_file(src: Path, dst: Path, manifest: list[dict[str, str]]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    parts = dst.parts
    package_index = parts.index(PACKAGE_NAME) if PACKAGE_NAME in parts else len(parts) - 2
    package_rel = Path(*parts[package_index + 1 :])
    manifest.append({"path": str(package_rel), "source": str(src.relative_to(REPO_ROOT))})


def copy_tree_filtered(
    src_rel: Path,
    dst_root: Path,
    manifest: list[dict[str, str]],
    suffixes: set[str],
    exclude_names: set[str] | None = None,
    dst_rel: Path | None = None,
) -> None:
    src = REPO_ROOT / src_rel
    if not src.exists():
        return

    exclude_names = exclude_names or set()
    dst_base = dst_root / (dst_rel if dst_rel is not None else src_rel)

    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src)
        if path.is_dir() or should_skip_dir(rel):
            continue
        if path.name in exclude_names:
            continue
        if path.suffix not in suffixes:
            continue
        if path.name.startswith("inspect_") and path.suffix == ".md":
            continue
        copy_file(path, dst_base / rel, manifest)


def copy_scripts(dst_root: Path, manifest: list[dict[str, str]]) -> None:
    src = REPO_ROOT / "scripts"
    dst = dst_root / "scripts"
    for path in sorted(src.glob("*.py")):
        copy_file(path, dst / path.name, manifest)


def copy_paper_figures_and_scripts(dst_root: Path, manifest: list[dict[str, str]]) -> None:
    for file_rel in PAPER_SCRIPT_FILES:
        src = REPO_ROOT / file_rel
        if src.exists():
            copy_file(src, dst_root / file_rel, manifest)
    copy_tree_filtered(
        Path("paper_scripts/figures"),
        dst_root,
        manifest,
        suffixes={".png", ".pdf"},
    )


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def model_slug_from_distance_dir(path: Path) -> str:
    return path.parent.name.replace("_distance_512", "")


def write_ag_news_random_cloud_summary(dst_root: Path, manifest: list[dict[str, str]]) -> None:
    """Write compact within/all/between summaries without shipping raw pair CSVs."""

    out_path = dst_root / "results/derived/ag_news_random_cloud_centered_cosine_by_layer.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows_out: list[dict[str, object]] = []
    for mode in ("mean_pool", "last_token"):
        base = REPO_ROOT / f"out/pass_2026-04-29/external_agnews_random64_full_model_distance_{mode}"
        for distance_path in sorted(base.glob("*_distance_512/layerwise_pair_distances_long.csv")):
            model = model_slug_from_distance_dir(distance_path)
            manifest_path = distance_path.parent / "pair_manifest.csv"
            category_by_pair: dict[str, tuple[str, str]] = {}
            for row in read_csv_rows(manifest_path):
                if row["pair_group"] == "ag_news_random_64_stratified":
                    category_by_pair[row["pair_id"]] = (row["category_a"], row["category_b"])

            by_layer: dict[int, dict[str, list[float]]] = defaultdict(
                lambda: {"within_label": [], "all_pairs": [], "between_label": []}
            )
            with distance_path.open(newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    if row["pair_group"] != "ag_news_random_64_stratified":
                        continue
                    if row["metric"] != "centered_cosine":
                        continue
                    layer = int(row["layer_index"])
                    value = float(row["distance"])
                    category_a, category_b = category_by_pair[row["pair_id"]]
                    by_layer[layer]["all_pairs"].append(value)
                    if category_a == category_b:
                        by_layer[layer]["within_label"].append(value)
                    else:
                        by_layer[layer]["between_label"].append(value)

            for layer, split_values in sorted(by_layer.items()):
                rows_out.append(
                    {
                        "extraction_mode": mode,
                        "model_slug": model,
                        "layer_index": layer,
                        "within_label_mean": mean(split_values["within_label"]),
                        "all_pairs_mean": mean(split_values["all_pairs"]),
                        "between_label_mean": mean(split_values["between_label"]),
                        "between_minus_within": mean(split_values["between_label"]) - mean(split_values["within_label"]),
                        "within_pair_count": len(split_values["within_label"]),
                        "all_pair_count": len(split_values["all_pairs"]),
                        "between_pair_count": len(split_values["between_label"]),
                    }
                )

    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows_out[0]))
        writer.writeheader()
        writer.writerows(rows_out)
    manifest.append({"path": str(out_path.relative_to(dst_root)), "source": "derived from excluded raw pairwise CSVs"})


def write_final_layer_contrasts(dst_root: Path, manifest: list[dict[str, str]]) -> None:
    summary_path = dst_root / "results/derived/final_layer_centered_cosine_contrasts.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    contrasts = [
        ("STS-B low minus high similarity", "stsb_low_similarity", "stsb_high_similarity"),
        ("AG News cross minus same topic", "ag_news_cross_topic", "ag_news_same_topic"),
        ("MIND random minus same category", "mind_news_random_64_category", "mind_news_same_category"),
        ("SimLex random minus correlated words", "word_random", "word_correlated"),
    ]

    rows: list[dict[str, object]] = []
    for mode in ("mean_pool", "last_token"):
        base = REPO_ROOT / f"out/pass_2026-04-29/external_agnews_random64_full_model_distance_{mode}"
        per_model: dict[str, dict[str, float]] = {}
        for path in sorted(base.glob("*_distance_512/layerwise_family_distance_summary.csv")):
            model = model_slug_from_distance_dir(path)
            selected = [row for row in read_csv_rows(path) if row["metric"] == "centered_cosine"]
            final_layer = max(int(row["layer_index"]) for row in selected)
            per_model[model] = {
                row["pair_group"]: float(row["mean"])
                for row in selected
                if int(row["layer_index"]) == final_layer
            }

        for label, control_group, related_group in contrasts:
            model_gaps = {
                model: values[control_group] - values[related_group]
                for model, values in per_model.items()
                if control_group in values and related_group in values
            }
            rows.append(
                {
                    "contrast": label,
                    "extraction_mode": mode,
                    "mean_gap": mean(model_gaps.values()),
                    "model_gaps_json": json.dumps(model_gaps, sort_keys=True),
                }
            )

    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest.append({"path": str(summary_path.relative_to(dst_root)), "source": "derived from layerwise_family_distance_summary.csv"})


def write_package_docs(dst_root: Path, manifest: list[dict[str, str]], output_zip: Path) -> None:
    readme = dst_root / "REPRODUCIBILITY_PACKAGE.md"
    readme.write_text(
        """# Reproducibility Package

This package is a clean GitHub-uploadable snapshot for the prompt-distance geometry paper.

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
./.venv/bin/python scripts/run_distance_extraction_pass.py \\
  --prompts prompt_suites/external_prompt_suite_stsb_agnews_words_512.jsonl \\
  --out_root out/pass_<date>/external_agnews_random64_full_model_distance_mean_pool \\
  --run_label distance_512 \\
  --extraction_mode mean_pool
```
""",
        encoding="utf-8",
    )
    manifest.append({"path": str(readme.relative_to(dst_root)), "source": "generated package documentation"})

    requirements = dst_root / "requirements.txt"
    requirements.write_text(
        "torch\ntransformers\ndatasets\nsentencepiece\nnumpy\nmatplotlib\npytest\n",
        encoding="utf-8",
    )
    manifest.append({"path": str(requirements.relative_to(dst_root)), "source": "generated minimal runtime requirements"})

    package_manifest = dst_root / "PACKAGE_MANIFEST.json"
    package_manifest.write_text(
        json.dumps(
            {
                "package_name": PACKAGE_NAME,
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "output_zip": str(output_zip),
                "file_count": len(manifest),
                "included_files": manifest,
                "excluded_notes": [
                    "paper drafts and manuscript files",
                    "progress files, logs, caches, virtualenvs, and git metadata",
                    "oversized raw pairwise CSVs unsuitable for normal GitHub uploads",
                ],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    manifest.append({"path": str(package_manifest.relative_to(dst_root)), "source": "generated package manifest"})


def build_package(output_zip: Path) -> Path:
    staging_parent = Path(tempfile.mkdtemp(prefix="iw_github_package_"))
    package_root = staging_parent / PACKAGE_NAME
    package_root.mkdir()
    manifest: list[dict[str, str]] = []

    for file_rel in TOP_LEVEL_FILES:
        src = REPO_ROOT / file_rel
        if src.exists():
            copy_file(src, package_root / file_rel, manifest)

    for dir_rel in TOP_LEVEL_DIRS:
        copy_tree_filtered(dir_rel, package_root, manifest, suffixes=CODE_SUFFIXES)

    copy_scripts(package_root, manifest)
    copy_paper_figures_and_scripts(package_root, manifest)

    if (REPO_ROOT / "insepct_graphs").exists():
        copy_tree_filtered(
            Path("insepct_graphs"),
            package_root,
            manifest,
            suffixes=GRAPH_SUFFIXES,
            dst_rel=Path("graphs/inspect_graphs"),
        )

    for result_root in RESULT_ROOTS:
        copy_tree_filtered(
            result_root,
            package_root,
            manifest,
            suffixes=RESULT_SUFFIXES,
            exclude_names=EXCLUDED_RESULT_NAMES,
        )

    write_ag_news_random_cloud_summary(package_root, manifest)
    write_final_layer_contrasts(package_root, manifest)
    write_package_docs(package_root, manifest, output_zip)

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    if output_zip.exists():
        output_zip.unlink()
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(package_root.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(staging_parent))

    return package_root


def main() -> None:
    args = parse_args()
    package_root = build_package(args.output)
    print(f"staging_root={package_root}")
    print(f"zip={args.output}")
    print(f"zip_size_bytes={args.output.stat().st_size}")


if __name__ == "__main__":
    main()
