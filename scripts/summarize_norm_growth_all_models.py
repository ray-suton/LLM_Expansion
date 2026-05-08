#!/usr/bin/env python3
"""Summarize all-model hidden-vector norm growth runs."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


MODEL_ORDER = [
    ("gpt2", "GPT-2"),
    ("phi4mini", "Phi-4-mini"),
    ("mistral7b", "Mistral-7B"),
    ("gemma3_12b", "Gemma-3-12B"),
]

METRIC_PREFIXES = [
    ("raw_norm_mean", "Raw vector norm", "raw norm", "||h_i||"),
    (
        "family_centered_norm_mean",
        "Family-centered norm",
        "family-centered norm",
        "||h_i - c_family||",
    ),
    (
        "global_centered_norm_mean",
        "Two-family/global-centered norm",
        "global-centered norm",
        "||h_i - c_all||",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_root", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--left_group", default="mind_meaningful_32")
    parser.add_argument("--right_group", default="mind_unigram_random_32")
    parser.add_argument("--left_label", default="meaningful")
    parser.add_argument("--right_label", default="unigram-random")
    parser.add_argument("--title", default="All-Model Norm Growth Results")
    parser.add_argument("--suite_label", default="32 meaningful MIND prompts and 32 length-matched unigram-random prompts")
    return parser.parse_args()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv_rows(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def f(value: object) -> float:
    return float(value)


def ratio(final: float, layer0: float) -> float:
    return final / layer0 if abs(layer0) > 1e-12 else float("nan")


def fmt(value: float) -> str:
    return f"{value:.4f}"


def load_layer0_final(run_root: Path, left_group: str, right_group: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for slug, model_name in MODEL_ORDER:
        path = run_root / f"{slug}_mean_pool" / "layerwise_prompt_norms_summary.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        frame = [
            row
            for row in read_csv_rows(path)
            if row["pair_group"] in {left_group, right_group}
        ]
        if not frame:
            raise ValueError(f"No requested groups in {path}")
        layer_indices = sorted({int(row["layer_index"]) for row in frame})
        layer0 = layer_indices[0]
        final_layer = layer_indices[-1]
        for group in (left_group, right_group):
            by_layer = {int(row["layer_index"]): row for row in frame if row["pair_group"] == group}
            if layer0 not in by_layer or final_layer not in by_layer:
                raise ValueError(f"Missing layer0/final for {slug}/{group}")
            start = by_layer[layer0]
            end = by_layer[final_layer]
            out: dict[str, object] = {
                "model_slug": slug,
                "model_name": model_name,
                "pair_group": group,
                "layer0_index": layer0,
                "final_layer_index": final_layer,
                "prompt_count": int(start["prompt_count"]),
            }
            for prefix, _, _, _ in METRIC_PREFIXES:
                layer0_value = f(start[prefix])
                final_value = f(end[prefix])
                out[f"{prefix}_layer0"] = layer0_value
                out[f"{prefix}_final"] = final_value
                out[f"{prefix}_growth"] = ratio(final_value, layer0_value)
            rows.append(out)
    return rows


def gap_rows(layer0_final_rows: list[dict[str, object]], left_group: str, right_group: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for slug, _ in MODEL_ORDER:
        left = next(row for row in layer0_final_rows if row["model_slug"] == slug and row["pair_group"] == left_group)
        right = next(row for row in layer0_final_rows if row["model_slug"] == slug and row["pair_group"] == right_group)
        out: dict[str, object] = {"model_slug": slug}
        for prefix, _, _, _ in METRIC_PREFIXES:
            out[f"{prefix}_final_random_minus_meaningful"] = f(right[f"{prefix}_final"]) - f(left[f"{prefix}_final"])
            out[f"{prefix}_growth_random_minus_meaningful"] = f(right[f"{prefix}_growth"]) - f(left[f"{prefix}_growth"])
        rows.append(out)
    return rows


def aggregate_rows(layer0_final_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    groups = list(dict.fromkeys(str(row["pair_group"]) for row in layer0_final_rows))
    for group in groups:
        group_rows = [row for row in layer0_final_rows if row["pair_group"] == group]
        out: dict[str, object] = {"pair_group": group, "model_count": len(group_rows)}
        for prefix, _, _, _ in METRIC_PREFIXES:
            out[f"median_{prefix}_growth"] = statistics.median(f(row[f"{prefix}_growth"]) for row in group_rows)
            out[f"median_{prefix}_final"] = statistics.median(f(row[f"{prefix}_final"]) for row in group_rows)
        rows.append(out)
    return rows


def prompt_examples(path: Path, left_group: str, right_group: str) -> tuple[str, str]:
    left = ""
    right = ""
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if not left and row.get("pair_group") == left_group:
                left = str(row.get("text", ""))
            if not right and row.get("pair_group") == right_group:
                right = str(row.get("text", ""))
            if left and right:
                return left, right
    return left, right


def markdown_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def write_brief(
    path: Path,
    args: argparse.Namespace,
    layer0_final: list[dict[str, object]],
    gaps: list[dict[str, object]],
    aggregates: list[dict[str, object]],
) -> None:
    model_slugs = ", ".join(f"`{slug}`" for slug, _ in MODEL_ORDER)
    model_count = len(MODEL_ORDER)
    lines = [
        f"# {args.title}",
        "",
        f"Run: {model_count}-model set ({model_slugs}), `mean_pool`, {args.suite_label}.",
        "",
        "Definitions:",
        "",
        "- raw norm: `||h_i||`",
        "- family-centered norm/radius: `||h_i - c_family||`; each prompt family uses its own layerwise centroid.",
        "- two-family/global-centered norm: `||h_i - c_all||`; the centroid is computed over both included prompt families together.",
        "",
        "Caution: growth ratios are not directly comparable across architectures because layer-0 scales differ sharply. Use per-model direction and final family gaps as the main comparison.",
        "",
        "## Per-model layer-0 to final results",
        "",
    ]
    for prefix, title, _, _ in METRIC_PREFIXES:
        lines.extend([f"### {title}", ""])
        rows = []
        for row in layer0_final:
            rows.append(
                [
                    f"`{row['model_slug']}`",
                    f"`{row['pair_group']}`",
                    fmt(f(row[f"{prefix}_layer0"])),
                    fmt(f(row[f"{prefix}_final"])),
                    fmt(f(row[f"{prefix}_growth"])),
                ]
            )
        lines.extend(markdown_table(["model", "family", "layer 0", "final", "final/layer0"], rows))
        lines.append("")

    lines.extend(["## Median growth across models", ""])
    aggregate_table = []
    for row in aggregates:
        aggregate_table.append(
            [
                f"`{row['pair_group']}`",
                fmt(f(row["median_raw_norm_mean_growth"])),
                fmt(f(row["median_family_centered_norm_mean_growth"])),
                fmt(f(row["median_global_centered_norm_mean_growth"])),
            ]
        )
    lines.extend(markdown_table(["family", "raw norm growth", "family-centered norm growth", "global-centered norm growth"], aggregate_table))
    lines.append("")

    lines.extend([f"## Final {args.right_label} minus {args.left_label} gaps by model", ""])
    gap_table = []
    for row in gaps:
        gap_table.append(
            [
                f"`{row['model_slug']}`",
                fmt(f(row["raw_norm_mean_final_random_minus_meaningful"])),
                fmt(f(row["family_centered_norm_mean_final_random_minus_meaningful"])),
                fmt(f(row["global_centered_norm_mean_final_random_minus_meaningful"])),
            ]
        )
    lines.extend(markdown_table(["model", "raw norm gap", "family-centered norm gap", "global-centered norm gap"], gap_table))
    lines.append("")

    right_higher = {
        prefix: sum(1 for row in gaps if f(row[f"{prefix}_final_random_minus_meaningful"]) > 0)
        for prefix, _, _, _ in METRIC_PREFIXES
    }
    lines.extend(
        [
            "## Interpretation",
            "",
            f"- Raw vector norms grow strongly from layer 0 to final layer in both `{args.left_group}` and `{args.right_group}` for all {model_count} models.",
            f"- Final raw norm is higher for `{args.right_group}` in {right_higher['raw_norm_mean']}/{model_count} models.",
            f"- Final family-centered radius is higher for `{args.right_group}` in {right_higher['family_centered_norm_mean']}/{model_count} models.",
            f"- Final global-centered radius is higher for `{args.right_group}` in {right_higher['global_centered_norm_mean']}/{model_count} models.",
            "- Therefore raw norm growth remains a broad representation dynamic, not semantic evidence by itself.",
            "- The family-centered radius is the cleaner within-family diagnostic because each condition is measured relative to its own prompt-family centroid.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_inspect(
    path: Path,
    args: argparse.Namespace,
    layer0_final: list[dict[str, object]],
    gaps: list[dict[str, object]],
) -> None:
    left_example, right_example = prompt_examples(Path(args.prompts), args.left_group, args.right_group)
    lines = [
        "# Inspect: Meaningful vs Unigram-Random Norm Growth",
        "",
        "## Purpose",
        "",
        "This inspect file is the audit-facing summary for the full-model norm-growth control. It tests whether hidden-state expansion is independent of lexical/topic coherence by comparing real MIND news sentences against nonsensical prompts sampled from the same selected word pool.",
        "",
        "## Prompt Families",
        "",
        f"- `{args.left_group}`: 32 real MIND news prompts, one selected prompt per subcategory.",
        f"- `{args.right_group}`: 32 length-matched unigram-random prompts sampled from the empirical word pool of the selected meaningful prompts.",
        "- The construction preserves the overall word distribution at the selected-suite level but destroys sentence order and semantic coherence.",
        "",
        "Example meaningful prompt:",
        "",
        f"> {left_example}",
        "",
        "Example unigram-random prompt:",
        "",
        f"> {right_example}",
        "",
        "## Metric Definitions",
        "",
        "- `raw_norm_mean`: average `||h_i||` within a family at each layer.",
        "- `family_centered_norm_mean`: average `||h_i - c_family||`; the meaningful and random families each use their own layerwise centroid.",
        "- `global_centered_norm_mean`: average `||h_i - c_all||`; `c_all` is computed over both families together.",
        "",
        "## Final-Layer Gaps",
        "",
    ]
    gap_table = []
    for row in gaps:
        gap_table.append(
            [
                f"`{row['model_slug']}`",
                fmt(f(row["raw_norm_mean_final_random_minus_meaningful"])),
                fmt(f(row["family_centered_norm_mean_final_random_minus_meaningful"])),
                fmt(f(row["global_centered_norm_mean_final_random_minus_meaningful"])),
            ]
        )
    lines.extend(markdown_table(["model", "random - meaningful raw", "random - meaningful family-centered", "random - meaningful global-centered"], gap_table))
    lines.extend(
        [
            "",
            "## Layer-0 To Final Snapshot",
            "",
        ]
    )
    snapshot_rows = []
    for row in layer0_final:
        snapshot_rows.append(
            [
                f"`{row['model_slug']}`",
                f"`{row['pair_group']}`",
                fmt(f(row["raw_norm_mean_final"])),
                fmt(f(row["family_centered_norm_mean_final"])),
                fmt(f(row["global_centered_norm_mean_final"])),
            ]
        )
    lines.extend(markdown_table(["model", "family", "final raw", "final family-centered", "final global-centered"], snapshot_rows))
    lines.extend(
        [
            "",
            "## Inspect-Level Reading",
            "",
            "The result separates two claims. First, raw vector magnitude expansion is generic: it appears for coherent news sentences and for nonsensical unigram-random prompts. Second, the centered radius asks a different question: how spread out are prompts inside their own family after removing that family's centroid? That metric is closer to the comparison requested here because the meaningful family is compared with the random family's own norm around its own center.",
            "",
            "This file should be read as a control result, not as the final semantic result. If random prompts also expand in raw norm, then expansion alone is not sufficient evidence of semantic recognition. Semantic/topic claims need separate structure-sensitive metrics.",
            "",
            "## Source Files",
            "",
            f"- Prompt suite: `{args.prompts}`",
            f"- Run root: `{args.run_root}`",
            f"- Combined CSVs and brief: `{args.out_dir}`",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    run_root = Path(args.run_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    layer0_final = load_layer0_final(run_root, args.left_group, args.right_group)
    gaps = gap_rows(layer0_final, args.left_group, args.right_group)
    aggregates = aggregate_rows(layer0_final)

    write_csv_rows(out_dir / "all_model_norm_growth_layer0_final.csv", layer0_final)
    write_csv_rows(out_dir / "all_model_norm_growth_random_minus_meaningful.csv", gaps)
    write_csv_rows(out_dir / "all_model_norm_growth_aggregate.csv", aggregates)
    write_brief(out_dir / "all_model_norm_growth_brief.md", args, layer0_final, gaps, aggregates)
    write_inspect(out_dir / "inspect_meaningful_vs_unigram_random_norm_growth.md", args, layer0_final, gaps)

    manifest = {
        "run_root": args.run_root,
        "prompts": args.prompts,
        "groups": [args.left_group, args.right_group],
        "models": [slug for slug, _ in MODEL_ORDER],
        "outputs": {
            "layer0_final": str(out_dir / "all_model_norm_growth_layer0_final.csv"),
            "gaps": str(out_dir / "all_model_norm_growth_random_minus_meaningful.csv"),
            "aggregate": str(out_dir / "all_model_norm_growth_aggregate.csv"),
            "brief": str(out_dir / "all_model_norm_growth_brief.md"),
            "inspect": str(out_dir / "inspect_meaningful_vs_unigram_random_norm_growth.md"),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
