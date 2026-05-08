#!/usr/bin/env python3
"""Extract pairwise and family-level expansion rates from distance outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from distance_extraction.expansion import compute_expansion_rate_result, load_pair_distance_frames

DEFAULT_EXCLUDE_MODELS: tuple[str, ...] = ()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--distance_roots",
        nargs="+",
        default=None,
        help="Directories containing per-model '*_distance_*' output directories.",
    )
    parser.add_argument(
        "--model_dirs",
        nargs="+",
        default=None,
        help="Explicit per-model distance output directories.",
    )
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--metrics", nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=None, help="Optional model slugs to include.")
    parser.add_argument(
        "--min_previous_distance",
        type=float,
        default=1e-4,
        help=(
            "Expansion-rate denominator floor. Pair transitions at or below this "
            "previous distance keep distances but get NaN expansion_rate."
        ),
    )
    parser.add_argument(
        "--exclude_models",
        nargs="+",
        default=list(DEFAULT_EXCLUDE_MODELS),
        help="Model slugs to skip.",
    )
    return parser.parse_args()


def discover_model_dirs(distance_roots: list[str] | None, model_dirs: list[str] | None) -> list[Path]:
    discovered = [Path(path) for path in model_dirs or []]
    for root in distance_roots or []:
        root_path = Path(root)
        if not root_path.exists():
            raise FileNotFoundError(root_path)
        discovered.extend(
            path
            for path in sorted(root_path.iterdir())
            if path.is_dir() and (path / "layerwise_pair_distances_long.csv").exists()
        )
    if not discovered:
        raise ValueError("Provide --distance_roots or --model_dirs with at least one model output directory")
    return list(dict.fromkeys(discovered))


def slug_from_dir(path: Path) -> str:
    name = path.name
    if "_distance_" in name:
        return name.split("_distance_", 1)[0]
    return name


def filter_model_dirs(paths: list[Path], models: list[str] | None, exclude_models: list[str]) -> list[Path]:
    included = set(models or [])
    excluded = set(exclude_models or [])
    selected = []
    for path in paths:
        slug = slug_from_dir(path)
        if included and slug not in included:
            continue
        if slug in excluded:
            continue
        selected.append(path)
    if not selected:
        raise ValueError("No model directories remained after model filters")
    return selected


def write_readme(
    *,
    out_dir: Path,
    model_dirs: list[Path],
    pair_rows: int,
    summary_rows: int,
    metrics: list[str] | None,
    excluded: list[str],
    min_previous_distance: float,
) -> None:
    lines = [
        "# Expansion Rate Outputs",
        "",
        "Expansion is computed pairwise before family aggregation.",
        "",
        "Definitions:",
        "",
        "- `residual_block`: current post-block residual-stream distance divided by previous residual-stream distance.",
        "- `attention_component`: attention module-output distance divided by the residual-stream distance entering that block.",
        "- `mlp_component`: MLP module-output distance divided by the residual-stream distance entering that block.",
        "- `log_expansion_rate`: natural log of `expansion_rate`; positive means expansion and negative means contraction.",
        f"- Pair transitions with previous distance <= `{min_previous_distance}` keep their raw distances but get `NaN` expansion rates.",
        "",
        "Important caveat: attention and MLP rows are component-delta surfaces captured from module outputs. They are not post-residual sublayer states.",
        "",
        "Inputs:",
        "",
    ]
    for path in model_dirs:
        lines.append(f"- `{path}`")
    lines.extend(
        [
            "",
            f"Metrics filter: `{metrics or 'all'}`",
            f"Excluded model slugs: `{excluded}`",
            f"Pair expansion rows: `{pair_rows}`",
            f"Family summary rows: `{summary_rows}`",
            "",
            "Files:",
            "",
            "- `layerwise_pair_expansion_rates.csv`",
            "- `layerwise_family_expansion_summary.csv`",
            "- `manifest.json`",
        ]
    )
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_dirs = discover_model_dirs(args.distance_roots, args.model_dirs)
    model_dirs = filter_model_dirs(model_dirs, args.models, args.exclude_models)
    long = load_pair_distance_frames(model_dirs)
    if args.metrics:
        long = long[long["metric"].isin(set(args.metrics))].copy()
    result = compute_expansion_rate_result(
        long,
        min_previous_distance=args.min_previous_distance,
    )

    pair_path = out_dir / "layerwise_pair_expansion_rates.csv"
    summary_path = out_dir / "layerwise_family_expansion_summary.csv"
    result.pair_expansion_rates.to_csv(pair_path, index=False)
    result.family_expansion_summary.to_csv(summary_path, index=False)

    manifest = {
        "model_dirs": [str(path) for path in model_dirs],
        "metrics": args.metrics,
        "models": args.models,
        "exclude_models": args.exclude_models,
        "min_previous_distance": args.min_previous_distance,
        "pair_expansion_rows": int(len(result.pair_expansion_rates)),
        "family_summary_rows": int(len(result.family_expansion_summary)),
        "pair_expansion_rates": str(pair_path),
        "family_expansion_summary": str(summary_path),
    }
    with (out_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    write_readme(
        out_dir=out_dir,
        model_dirs=model_dirs,
        pair_rows=len(result.pair_expansion_rates),
        summary_rows=len(result.family_expansion_summary),
        metrics=args.metrics,
        excluded=args.exclude_models,
        min_previous_distance=args.min_previous_distance,
    )
    print(f"Wrote {pair_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
