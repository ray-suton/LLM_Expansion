#!/usr/bin/env python3
"""Run the current layerwise distance-extraction pass for the target models."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from distance_extraction.config import DEFAULT_EXTRACTION_MODE, DEFAULT_METRICS

DEFAULT_DATE_TAG = datetime.now(timezone.utc).date().isoformat()
DEFAULT_OUT_ROOT = f"out/pass_{DEFAULT_DATE_TAG}"
DEFAULT_RUN_LABEL = "distance_320"
DEFAULT_PROMPTS = "prompt_suites/synthetic_prompt_suite_320.jsonl"


@dataclass(frozen=True)
class ModelSpec:
    model: str
    slug: str
    batch_size: int
    trust_remote_code: bool = False


MODEL_SPECS = [
    ModelSpec("openai-community/gpt2", "gpt2", batch_size=8),
    ModelSpec("microsoft/Phi-4-mini-instruct", "phi4mini", batch_size=1),
    ModelSpec("mistralai/Mistral-7B-v0.1", "mistral7b", batch_size=1),
    ModelSpec("google/gemma-3-12b-pt", "gemma3_12b", batch_size=1),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", default=DEFAULT_PROMPTS)
    parser.add_argument("--out_root", default=DEFAULT_OUT_ROOT)
    parser.add_argument("--date_tag", default=DEFAULT_DATE_TAG)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--distance_block", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--extraction_mode",
        choices=("mean_pool", "last_token"),
        default=DEFAULT_EXTRACTION_MODE,
    )
    parser.add_argument("--max_prompts", type=int, default=None)
    parser.add_argument("--run_label", default=DEFAULT_RUN_LABEL)
    parser.add_argument("--metrics", nargs="+", default=list(DEFAULT_METRICS), choices=list(DEFAULT_METRICS))
    parser.add_argument("--models", nargs="+", default=None, help="Optional slugs to run.")
    parser.add_argument(
        "--capture_block_components",
        action="store_true",
        help="Capture attention and MLP module-output surfaces for expansion-rate diagnostics.",
    )
    parser.add_argument("--skip_existing_ok", action="store_true")
    return parser.parse_args()


def build_command(spec: ModelSpec, args: argparse.Namespace, out_dir: Path) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "distance_extraction.cli",
        "--model",
        spec.model,
        "--prompts",
        args.prompts,
        "--out_dir",
        str(out_dir),
        "--device",
        args.device,
        "--max_length",
        str(args.max_length),
        "--batch_size",
        str(spec.batch_size),
        "--distance_block",
        str(args.distance_block),
        "--seed",
        str(args.seed),
        "--extraction_mode",
        args.extraction_mode,
        "--metrics",
        *args.metrics,
    ]
    if args.capture_block_components:
        command.append("--capture_block_components")
    if args.max_prompts is not None:
        command.extend(["--max_prompts", str(args.max_prompts)])
    if spec.trust_remote_code:
        command.append("--trust_remote_code")
    return command


def completed(out_dir: Path, extraction_mode: str, capture_block_components: bool = False) -> bool:
    required = [
        out_dir / "layerwise_family_distance_summary.csv",
        out_dir / "layerwise_pair_distances_long.csv",
        out_dir / "layerwise_family_extrema.csv",
        out_dir / "pair_manifest.csv",
        out_dir / "README_results.txt",
    ]
    if not all(path.exists() for path in required):
        return False
    with (out_dir / "layerwise_family_distance_summary.csv").open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        first = next(reader, None)
        if not first or first.get("extraction_mode") != extraction_mode:
            return False
        if not capture_block_components:
            return True
        layer_types = {str(first.get("layer_type", ""))}
        layer_types.update(str(row.get("layer_type", "")) for row in reader)
    return {"attention", "mlp"}.issubset(layer_types)


def main() -> None:
    args = parse_args()
    selected_slugs = set(args.models or [spec.slug for spec in MODEL_SPECS])
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for spec in MODEL_SPECS:
        if spec.slug not in selected_slugs:
            continue
        out_dir = out_root / f"{spec.slug}_{args.run_label}"
        if args.skip_existing_ok and completed(
            out_dir,
            args.extraction_mode,
            args.capture_block_components,
        ):
            rows.append(
                {
                    "model": spec.model,
                    "slug": spec.slug,
                    "status": "skipped_existing_ok",
                    "extraction_mode": args.extraction_mode,
                    "capture_block_components": args.capture_block_components,
                }
            )
            continue
        command = build_command(spec, args, out_dir)
        started_at = datetime.now(timezone.utc).isoformat()
        print(f"\n=== Running {spec.model} -> {out_dir} ===", flush=True)
        print(" ".join(command), flush=True)
        result = subprocess.run(command, check=False)
        finished_at = datetime.now(timezone.utc).isoformat()
        status = (
            "ok"
            if result.returncode == 0
            and completed(out_dir, args.extraction_mode, args.capture_block_components)
            else "failed"
        )
        rows.append(
            {
                "model": spec.model,
                "slug": spec.slug,
                "status": status,
                "returncode": int(result.returncode),
                "out_dir": str(out_dir),
                "extraction_mode": args.extraction_mode,
                "capture_block_components": args.capture_block_components,
                "started_at": started_at,
                "finished_at": finished_at,
                "spec": asdict(spec),
            }
        )
        if status != "ok":
            break

    status_path = out_root / f"distance_extraction_status_{args.date_tag}.json"
    with status_path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)
    print(f"\nWrote status: {status_path}")


if __name__ == "__main__":
    main()
