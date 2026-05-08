"""Command-line entrypoint for the reusable distance extraction pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from distance_extraction.analysis import run_layerwise_distance_analysis
from distance_extraction.config import DEFAULT_EXTRACTION_MODE, DEFAULT_METRICS, DistanceRunConfig
from distance_extraction.hidden_states import HiddenStateExtractor
from distance_extraction.outputs import write_all_outputs
from distance_extraction.pairs import build_pair_manifests
from distance_extraction.prompts import load_prompt_records, subsample_prompt_records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--distance_block", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--extraction_mode",
        choices=("mean_pool", "last_token"),
        default=DEFAULT_EXTRACTION_MODE,
    )
    parser.add_argument("--max_prompts", type=int, default=None)
    parser.add_argument("--exact_length", type=int, default=None)
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--exclude_embedding", action="store_true")
    parser.add_argument("--exclude_final_transformer_output", action="store_true")
    parser.add_argument(
        "--capture_block_components",
        action="store_true",
        help=(
            "Also hook each transformer block's attention and MLP module outputs. "
            "These are component-delta surfaces for sub-block expansion analysis, "
            "not residual-stream post-attention states."
        ),
    )
    parser.add_argument("--metrics", nargs="+", default=list(DEFAULT_METRICS), choices=list(DEFAULT_METRICS))
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = DistanceRunConfig(
        model=args.model,
        prompts=Path(args.prompts),
        out_dir=Path(args.out_dir),
        metrics=tuple(args.metrics),
        device=args.device,
        max_length=args.max_length,
        batch_size=args.batch_size,
        distance_block=args.distance_block,
        seed=args.seed,
        extraction_mode=args.extraction_mode,
        trust_remote_code=args.trust_remote_code,
        max_prompts=args.max_prompts,
        exact_length=args.exact_length,
        include_embedding=not args.exclude_embedding,
        include_final_transformer_output=not args.exclude_final_transformer_output,
        capture_block_components=args.capture_block_components,
    )
    records = subsample_prompt_records(load_prompt_records(config.prompts), config.max_prompts, config.seed)
    encoded = HiddenStateExtractor(config).extract(records)
    pair_manifests = build_pair_manifests(encoded.records, config.seed)
    result = run_layerwise_distance_analysis(
        model=config.model,
        encoded=encoded,
        pair_manifests=pair_manifests,
        metrics=config.metrics,
    )
    write_all_outputs(result, config.out_dir, config.model, config.metrics)


if __name__ == "__main__":
    main()
