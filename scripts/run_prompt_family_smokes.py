#!/usr/bin/env python3
"""Build and summarize small prompt-family smoke experiments."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd
from datasets import load_dataset


PROMPT_SUITE = Path("prompt_suites/external_prompt_suite_stsb_agnews_words_512.jsonl")
DEFAULT_OUT_ROOT = Path("out/pass_2026-04-29/prompt_family_smokes")


ANTONYM_CONCEPT_PAIRS = {
    ("able", "unable"),
    ("accept", "reject"),
    ("active", "inactive"),
    ("add", "remove"),
    ("admit", "deny"),
    ("after", "before"),
    ("allow", "ban"),
    ("alive", "dead"),
    ("arrive", "leave"),
    ("attack", "defend"),
    ("begin", "end"),
    ("buy", "sell"),
    ("can", "cannot"),
    ("close", "open"),
    ("come", "go"),
    ("connect", "disconnect"),
    ("cut", "join"),
    ("day", "night"),
    ("dead", "alive"),
    ("decline", "rise"),
    ("decrease", "increase"),
    ("deny", "confirm"),
    ("different", "same"),
    ("early", "late"),
    ("enter", "exit"),
    ("fail", "succeed"),
    ("fall", "rise"),
    ("fast", "slow"),
    ("first", "last"),
    ("gain", "lose"),
    ("guilty", "innocent"),
    ("high", "low"),
    ("higher", "lower"),
    ("hot", "cold"),
    ("include", "exclude"),
    ("increase", "decrease"),
    ("inside", "outside"),
    ("legal", "illegal"),
    ("long", "short"),
    ("lose", "win"),
    ("lost", "won"),
    ("major", "minor"),
    ("new", "old"),
    ("pass", "fail"),
    ("positive", "negative"),
    ("private", "public"),
    ("profit", "loss"),
    ("raise", "lower"),
    ("rise", "fall"),
    ("same", "different"),
    ("small", "large"),
    ("start", "stop"),
    ("strong", "weak"),
    ("support", "oppose"),
    ("up", "down"),
    ("win", "lose"),
    ("won", "lost"),
    ("yes", "no"),
}


CONCEPT_ALIASES = {
    "accepted": "accept",
    "accepts": "accept",
    "accepting": "accept",
    "active": "active",
    "added": "add",
    "adds": "add",
    "admitted": "admit",
    "admits": "admit",
    "allowed": "allow",
    "allows": "allow",
    "banned": "ban",
    "banning": "ban",
    "began": "begin",
    "begins": "begin",
    "beginning": "begin",
    "bought": "buy",
    "buying": "buy",
    "came": "come",
    "cannot": "cannot",
    "can't": "cannot",
    "closed": "close",
    "closes": "close",
    "closing": "close",
    "confirmed": "confirm",
    "confirms": "confirm",
    "connected": "connect",
    "connecting": "connect",
    "could": "can",
    "cutting": "cut",
    "decreased": "decrease",
    "decreases": "decrease",
    "decreasing": "decrease",
    "declined": "decline",
    "declines": "decline",
    "denied": "deny",
    "denies": "deny",
    "different": "different",
    "died": "dead",
    "dies": "dead",
    "disconnected": "disconnect",
    "downturn": "down",
    "ended": "end",
    "ending": "end",
    "entered": "enter",
    "entering": "enter",
    "exited": "exit",
    "exits": "exit",
    "failed": "fail",
    "fails": "fail",
    "falling": "fall",
    "fell": "fall",
    "gained": "gain",
    "gains": "gain",
    "goes": "go",
    "going": "go",
    "illegal": "illegal",
    "included": "include",
    "includes": "include",
    "increased": "increase",
    "increases": "increase",
    "increasing": "increase",
    "inside": "inside",
    "larger": "large",
    "late": "late",
    "leaves": "leave",
    "leaving": "leave",
    "left": "leave",
    "legal": "legal",
    "longer": "long",
    "losing": "lose",
    "losses": "loss",
    "lowered": "lower",
    "lowering": "lower",
    "lowest": "low",
    "newer": "new",
    "oldest": "old",
    "opened": "open",
    "opening": "open",
    "opposed": "oppose",
    "opposes": "oppose",
    "outside": "outside",
    "passed": "pass",
    "passes": "pass",
    "private": "private",
    "profits": "profit",
    "public": "public",
    "raised": "raise",
    "raises": "raise",
    "rejected": "reject",
    "rejects": "reject",
    "removed": "remove",
    "removes": "remove",
    "rose": "rise",
    "rises": "rise",
    "rising": "rise",
    "same": "same",
    "sells": "sell",
    "selling": "sell",
    "shorter": "short",
    "smaller": "small",
    "stopped": "stop",
    "stops": "stop",
    "stronger": "strong",
    "succeeded": "succeed",
    "succeeds": "succeed",
    "supported": "support",
    "supports": "support",
    "unable": "unable",
    "uptrend": "up",
    "weaker": "weak",
    "winning": "win",
    "wins": "win",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build")
    build.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    build.add_argument("--seed", type=int, default=0)
    build.add_argument("--count", type=int, default=10)

    triplets = subparsers.add_parser("build-triplets")
    triplets.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    triplets.add_argument("--count", type=int, default=10)

    summarize = subparsers.add_parser("summarize")
    summarize.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)

    summarize_triplets = subparsers.add_parser("summarize-triplets")
    summarize_triplets.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    return parser.parse_args()


def normalize_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value).replace("\u00a0", " ")).strip()


def text_key(text: str) -> str:
    return normalize_text(text).casefold()


def word_count(text: str) -> int:
    return len(text.split())


def tokens(text: str) -> list[str]:
    return [match.group(0).casefold() for match in re.finditer(r"[a-z]+(?:'[a-z]+)?", text.casefold())]


def content_tokens(text: str) -> set[str]:
    stop = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "with",
    }
    return {token for token in tokens(text) if token not in stop}


def concepts(text: str) -> set[str]:
    found = set()
    for token in tokens(text):
        found.add(CONCEPT_ALIASES.get(token, token))
    return found


def antonym_hits(left: str, right: str) -> list[str]:
    left_concepts = concepts(left)
    right_concepts = concepts(right)
    hits = []
    for a, b in sorted(ANTONYM_CONCEPT_PAIRS):
        left_has_a = a in left_concepts
        left_has_b = b in left_concepts
        right_has_a = a in right_concepts
        right_has_b = b in right_concepts
        if (left_has_a and right_has_b and not left_has_b and not right_has_a) or (
            left_has_b and right_has_a and not left_has_a and not right_has_b
        ):
            hits.append(f"{a}/{b}")
    return hits


def lexical_overlap(left: str, right: str) -> float:
    left_tokens = content_tokens(left)
    right_tokens = content_tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def load_jsonl(path: Path) -> list[dict[str, object]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(rows: Iterable[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def designed_row(
    *,
    row_id: str,
    text: str,
    pair_group: str,
    pair_family: str,
    pair_kind: str,
    pair_id: str,
    item_index: int,
    category: str,
    macro_domain: str,
    source_dataset: str,
    source_split: str,
    extra: dict[str, object],
) -> dict[str, object]:
    row = {
        "id": row_id,
        "text": text,
        "cohort": pair_group,
        "pair_group": pair_group,
        "pair_family": pair_family,
        "pair_kind": pair_kind,
        "pair_selection": "designed",
        "designed_pair_id": pair_id,
        "item_index_in_pair": item_index,
        "category": category,
        "macro_domain": macro_domain,
        "source_dataset": source_dataset,
        "source_split": source_split,
        "word_count": word_count(text),
    }
    row.update(extra)
    return row


def select_high_similarity_rows(count: int) -> tuple[list[dict[str, object]], set[str]]:
    rows = load_jsonl(PROMPT_SUITE)
    high_rows = [row for row in rows if row.get("pair_group") == "stsb_high_similarity"]
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in high_rows:
        grouped[str(row["designed_pair_id"])].append(row)

    selected_rows: list[dict[str, object]] = []
    used_texts: set[str] = set()
    for out_idx, pair_id in enumerate(sorted(grouped)[:count]):
        items = sorted(grouped[pair_id], key=lambda item: int(item["item_index_in_pair"]))
        for item_index, source in enumerate(items):
            text = str(source["text"])
            selected_rows.append(
                designed_row(
                    row_id=f"stsb_high_similarity_smoke_{out_idx:03d}_{item_index}",
                    text=text,
                    pair_group="stsb_high_similarity_smoke",
                    pair_family="stsb_sentence_pair",
                    pair_kind="high_similarity",
                    pair_id=f"stsb_high_similarity_smoke_{out_idx:03d}",
                    item_index=item_index,
                    category="high_similarity",
                    macro_domain="semantic_similarity",
                    source_dataset="stsb",
                    source_split=str(source.get("source_split", "train")),
                    extra={
                        "source_row_index": source.get("source_row_index"),
                        "source_index": source.get("source_index"),
                        "source_side": source.get("source_side"),
                        "stsb_score": source.get("stsb_score"),
                        "smoke_source": "current_prompt_suite",
                    },
                )
            )
            used_texts.add(text_key(text))
    return selected_rows, used_texts


def mine_stsb_antonym_rows(count: int, used_texts: set[str]) -> list[dict[str, object]]:
    dataset = load_dataset("glue", "stsb", split="train")
    candidates: list[dict[str, object]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for row_index, row in enumerate(dataset):
        left = normalize_text(row["sentence1"])
        right = normalize_text(row["sentence2"])
        if not left or not right:
            continue
        pair_key = tuple(sorted([text_key(left), text_key(right)]))
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)
        if text_key(left) in used_texts or text_key(right) in used_texts:
            continue
        hits = antonym_hits(left, right)
        if not hits:
            continue
        if set(hits) == {"yes/no"}:
            continue
        joined = f"{left} {right}".casefold()
        if "answer yes" in joined or "answer no" in joined or "than per cent" in joined:
            continue
        left_count = word_count(left)
        right_count = word_count(right)
        if min(left_count, right_count) < 3 or max(left_count, right_count) > 80:
            continue
        ratio = min(left_count, right_count) / max(left_count, right_count)
        overlap = lexical_overlap(left, right)
        score = float(row["label"])
        candidates.append(
            {
                "row_index": row_index,
                "source_index": row.get("idx", row_index),
                "sentence1": left,
                "sentence2": right,
                "score": score,
                "antonym_hits": hits,
                "overlap": overlap,
                "word_count_ratio": ratio,
            }
        )

    def rank(candidate: dict[str, object]) -> tuple[float, float, float]:
        score = float(candidate["score"])
        overlap = float(candidate["overlap"])
        ratio = float(candidate["word_count_ratio"])
        return (-overlap, abs(score - 1.5), -ratio)

    selected = sorted(candidates, key=rank)[:count]
    if len(selected) < count:
        raise RuntimeError(f"Only mined {len(selected)} STS-B antonym candidates; requested {count}")

    rows: list[dict[str, object]] = []
    for out_idx, candidate in enumerate(selected):
        pair_id = f"stsb_antonym_contrast_smoke_{out_idx:03d}"
        for item_index, side in enumerate(["sentence1", "sentence2"]):
            text = str(candidate[side])
            rows.append(
                designed_row(
                    row_id=f"{pair_id}_{side}",
                    text=text,
                    pair_group="stsb_antonym_contrast_smoke",
                    pair_family="stsb_sentence_pair",
                    pair_kind="antonym_contrast",
                    pair_id=pair_id,
                    item_index=item_index,
                    category="antonym_contrast",
                    macro_domain="semantic_contrast",
                    source_dataset="stsb",
                    source_split="train",
                    extra={
                        "source_row_index": candidate["row_index"],
                        "source_index": candidate["source_index"],
                        "source_side": side,
                        "stsb_score": round(float(candidate["score"]), 4),
                        "antonym_hits": ";".join(candidate["antonym_hits"]),
                        "lexical_overlap": round(float(candidate["overlap"]), 4),
                        "word_count_ratio": round(float(candidate["word_count_ratio"]), 4),
                    },
                )
            )
    return rows


def scramble_words(text: str, rng: random.Random) -> str:
    words = text.split()
    shuffled = words[:]
    for _ in range(10):
        rng.shuffle(shuffled)
        if shuffled != words:
            break
    return " ".join(shuffled)


def select_agnews_scramble_rows(count: int, seed: int) -> list[dict[str, object]]:
    rows = load_jsonl(PROMPT_SUITE)
    same = [row for row in rows if row.get("pair_group") == "ag_news_same_topic"]
    cross = [row for row in rows if row.get("pair_group") == "ag_news_cross_topic"]
    selected = (same[: count // 2]) + (cross[: count - count // 2])
    rng = random.Random(seed)
    output_rows: list[dict[str, object]] = []
    for idx, source in enumerate(selected):
        text = str(source["text"])
        scrambled = scramble_words(text, rng)
        pair_id = f"ag_news_scramble_smoke_{idx:03d}"
        common = {
            "source_row_index": source.get("source_row_index"),
            "source_index": source.get("source_index"),
            "source_pair_group": source.get("pair_group"),
            "source_label": source.get("category"),
            "smoke_source": "current_prompt_suite",
        }
        output_rows.append(
            designed_row(
                row_id=f"{pair_id}_original",
                text=text,
                pair_group="ag_news_scramble_smoke",
                pair_family="ag_news_article_scramble",
                pair_kind="original_vs_scrambled",
                pair_id=pair_id,
                item_index=0,
                category=f"ag_news_{source.get('category', 'unknown')}",
                macro_domain="topic_article_scramble",
                source_dataset="ag_news",
                source_split=str(source.get("source_split", "train")),
                extra={**common, "scramble_role": "original"},
            )
        )
        output_rows.append(
            designed_row(
                row_id=f"{pair_id}_scrambled",
                text=scrambled,
                pair_group="ag_news_scramble_smoke",
                pair_family="ag_news_article_scramble",
                pair_kind="original_vs_scrambled",
                pair_id=pair_id,
                item_index=1,
                category=f"ag_news_{source.get('category', 'unknown')}",
                macro_domain="topic_article_scramble",
                source_dataset="ag_news",
                source_split=str(source.get("source_split", "train")),
                extra={
                    **common,
                    "scramble_role": "scrambled",
                    "original_text": text,
                },
            )
        )
    return output_rows


def build(out_root: Path, count: int, seed: int) -> None:
    high_rows, used_texts = select_high_similarity_rows(count)
    antonym_rows = mine_stsb_antonym_rows(count, used_texts)
    agnews_rows = select_agnews_scramble_rows(count, seed)

    antonym_dir = out_root / "stsb_antonym_vs_high"
    scramble_dir = out_root / "agnews_scramble"
    write_jsonl(high_rows + antonym_rows, antonym_dir / "prompts.jsonl")
    write_jsonl(agnews_rows, scramble_dir / "prompts.jsonl")

    with (out_root / "build_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "antonym_prompt_file": str(antonym_dir / "prompts.jsonl"),
                "agnews_scramble_prompt_file": str(scramble_dir / "prompts.jsonl"),
                "count_per_smoke_family": count,
                "seed": seed,
            },
            handle,
            indent=2,
        )


def select_stsb_triplet_rows(count: int) -> list[dict[str, object]]:
    dataset = load_dataset("glue", "stsb", split="train")
    by_anchor: dict[str, dict[str, list[dict[str, object]]]] = defaultdict(lambda: {"high": [], "low": []})
    for row_index, row in enumerate(dataset):
        left = normalize_text(row["sentence1"])
        right = normalize_text(row["sentence2"])
        score = float(row["label"])
        if not left or not right or text_key(left) == text_key(right):
            continue
        for source_side, anchor, partner in [
            ("sentence1", left, right),
            ("sentence2", right, left),
        ]:
            item = {
                "row_index": row_index,
                "source_index": row.get("idx", row_index),
                "source_side": source_side,
                "anchor": anchor,
                "partner": partner,
                "score": score,
            }
            if score >= 4.0:
                by_anchor[text_key(anchor)]["high"].append(item)
            if score <= 1.5:
                by_anchor[text_key(anchor)]["low"].append(item)

    candidates: list[dict[str, object]] = []
    for bucket in by_anchor.values():
        if not bucket["high"] or not bucket["low"]:
            continue
        high = sorted(bucket["high"], key=lambda item: (-float(item["score"]), word_count(str(item["partner"]))))[0]
        low = sorted(bucket["low"], key=lambda item: (float(item["score"]), -word_count(str(item["partner"]))))[0]
        anchor = str(high["anchor"])
        candidates.append(
            {
                "anchor": anchor,
                "high": high,
                "low": low,
                "high_score": float(high["score"]),
                "low_score": float(low["score"]),
                "anchor_words": word_count(anchor),
            }
        )

    def rank(candidate: dict[str, object]) -> tuple[float, float, int, str]:
        return (
            -float(candidate["high_score"]),
            float(candidate["low_score"]),
            abs(int(candidate["anchor_words"]) - 8),
            str(candidate["anchor"]),
        )

    selected: list[dict[str, object]] = []
    used_texts: set[str] = set()
    for candidate in sorted(candidates, key=rank):
        texts = {
            text_key(str(candidate["anchor"])),
            text_key(str(candidate["high"]["partner"])),
            text_key(str(candidate["low"]["partner"])),
        }
        if len(texts) != 3 or texts & used_texts:
            continue
        selected.append(candidate)
        used_texts.update(texts)
        if len(selected) == count:
            break
    if len(selected) < count:
        raise RuntimeError(f"Only selected {len(selected)} STS-B triplets; requested {count}")

    rows: list[dict[str, object]] = []
    for triplet_idx, triplet in enumerate(selected):
        triplet_id = f"stsb_triplet_smoke_{triplet_idx:03d}"
        anchor = str(triplet["anchor"])
        high = triplet["high"]
        low = triplet["low"]
        specs = [
            (
                "stsb_triplet_same_meaning_smoke",
                "same_meaning",
                "semantic_similarity",
                f"{triplet_id}_same",
                str(high["partner"]),
                high,
            ),
            (
                "stsb_triplet_different_meaning_smoke",
                "different_meaning",
                "semantic_difference",
                f"{triplet_id}_different",
                str(low["partner"]),
                low,
            ),
        ]
        for pair_group, pair_kind, macro_domain, pair_id, partner, source in specs:
            for item_index, (role, text) in enumerate([("anchor", anchor), ("partner", partner)]):
                rows.append(
                    designed_row(
                        row_id=f"{pair_id}_{role}",
                        text=text,
                        pair_group=pair_group,
                        pair_family="stsb_sentence_triplet",
                        pair_kind=pair_kind,
                        pair_id=pair_id,
                        item_index=item_index,
                        category=pair_kind,
                        macro_domain=macro_domain,
                        source_dataset="stsb",
                        source_split="train",
                        extra={
                            "triplet_id": triplet_id,
                            "triplet_role": role,
                            "source_row_index": source["row_index"],
                            "source_index": source["source_index"],
                            "source_side": source["source_side"],
                            "stsb_score": round(float(source["score"]), 4),
                            "anchor_text": anchor,
                        },
                    )
                )
    return rows


def build_triplets(out_root: Path, count: int) -> None:
    triplet_dir = out_root / "stsb_triplets"
    rows = select_stsb_triplet_rows(count)
    write_jsonl(rows, triplet_dir / "prompts.jsonl")


def final_layer_summary(summary: pd.DataFrame) -> pd.DataFrame:
    final_layer = int(summary["layer_index"].max())
    rows = summary[summary["layer_index"] == final_layer].copy()
    return rows


def metric_series(summary: pd.DataFrame, metric: str) -> pd.DataFrame:
    rows = summary[(summary["metric"] == metric) & (summary["pair_scope"] == "designed_pairs")].copy()
    return rows.sort_values(["pair_group", "layer_index"])


def plot_group_metric(summary: pd.DataFrame, metric: str, y_col: str, ylabel: str, title: str, path: Path) -> None:
    rows = metric_series(summary, metric)
    fig, ax = plt.subplots(figsize=(8, 5))
    for pair_group, group in rows.groupby("pair_group", sort=True):
        values = group[y_col].to_numpy(dtype=float)
        if metric == "raw_cosine" and y_col == "mean":
            values = 1.0 - values
        ax.plot(group["layer_index"], values, marker="o", linewidth=2.0, label=pair_group)
    ax.set_xlabel("Layer index")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_scramble_pairs(pair_distances: pd.DataFrame, metric: str, path: Path) -> None:
    rows = pair_distances[(pair_distances["metric"] == metric) & (pair_distances["pair_scope"] == "designed_pairs")]
    fig, ax = plt.subplots(figsize=(8, 5))
    for pair_id, group in rows.groupby("pair_id", sort=True):
        y = group.sort_values("layer_index")["distance"].to_numpy(dtype=float)
        if metric == "raw_cosine":
            y = 1.0 - y
        ax.plot(group.sort_values("layer_index")["layer_index"], y, alpha=0.6, linewidth=1.3, label=pair_id)
    ax.set_xlabel("Layer index")
    ax.set_ylabel("raw cosine similarity" if metric == "raw_cosine" else "centered cosine distance")
    ax.set_title("AG News original vs scrambled per-pair trajectories")
    ax.grid(alpha=0.25)
    if rows["pair_id"].nunique() <= 12:
        ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def summarize(out_root: Path) -> None:
    antonym_dir = out_root / "stsb_antonym_vs_high" / "gpt2_mean_pool"
    scramble_dir = out_root / "agnews_scramble" / "gpt2_mean_pool"
    ant_summary = pd.read_csv(antonym_dir / "layerwise_family_distance_summary.csv")
    scr_summary = pd.read_csv(scramble_dir / "layerwise_family_distance_summary.csv")
    ant_pairs = pd.read_csv(antonym_dir / "layerwise_pair_distances_long.csv")
    scr_pairs = pd.read_csv(scramble_dir / "layerwise_pair_distances_long.csv")

    plot_dir = out_root / "plots"
    plot_group_metric(
        ant_summary,
        "centered_cosine",
        "mean",
        "centered cosine distance",
        "STS-B high similarity vs mined antonym contrast",
        plot_dir / "stsb_high_vs_antonym_centered_cosine.png",
    )
    plot_group_metric(
        ant_summary,
        "raw_cosine",
        "mean",
        "raw cosine similarity",
        "STS-B high similarity vs mined antonym contrast",
        plot_dir / "stsb_high_vs_antonym_raw_cosine_similarity.png",
    )
    plot_group_metric(
        scr_summary,
        "centered_cosine",
        "mean",
        "centered cosine distance",
        "AG News original vs scrambled",
        plot_dir / "agnews_scramble_centered_cosine.png",
    )
    plot_group_metric(
        scr_summary,
        "raw_cosine",
        "mean",
        "raw cosine similarity",
        "AG News original vs scrambled",
        plot_dir / "agnews_scramble_raw_cosine_similarity.png",
    )
    plot_scramble_pairs(scr_pairs, "centered_cosine", plot_dir / "agnews_scramble_per_pair_centered_cosine.png")
    plot_scramble_pairs(scr_pairs, "raw_cosine", plot_dir / "agnews_scramble_per_pair_raw_cosine_similarity.png")

    final_ant = final_layer_summary(ant_summary)
    final_scr = final_layer_summary(scr_summary)

    def final_value(frame: pd.DataFrame, pair_group: str, metric: str, column: str = "mean") -> float:
        row = frame[(frame["pair_group"] == pair_group) & (frame["metric"] == metric)].iloc[0]
        value = float(row[column])
        if metric == "raw_cosine":
            return 1.0 - value
        return value

    ant_rows = []
    for pair_group in ["stsb_high_similarity_smoke", "stsb_antonym_contrast_smoke"]:
        ant_rows.append(
            {
                "pair_group": pair_group,
                "final_raw_cosine_similarity": final_value(final_ant, pair_group, "raw_cosine"),
                "final_centered_cosine_distance": final_value(final_ant, pair_group, "centered_cosine"),
            }
        )
    scr_rows = [
        {
            "pair_group": "ag_news_scramble_smoke",
            "final_raw_cosine_similarity": final_value(final_scr, "ag_news_scramble_smoke", "raw_cosine"),
            "final_centered_cosine_distance": final_value(final_scr, "ag_news_scramble_smoke", "centered_cosine"),
        }
    ]

    ant_pair_final = ant_pairs[
        (ant_pairs["layer_index"] == ant_pairs["layer_index"].max())
        & (ant_pairs["metric"].isin(["raw_cosine", "centered_cosine"]))
    ].copy()
    scr_pair_final = scr_pairs[
        (scr_pairs["layer_index"] == scr_pairs["layer_index"].max())
        & (scr_pairs["metric"].isin(["raw_cosine", "centered_cosine"]))
    ].copy()

    with (out_root / "smoke_summary.md").open("w", encoding="utf-8") as handle:
        handle.write("# Prompt Family Smoke Summary\n\n")
        handle.write("Model: `openai-community/gpt2`\n\n")
        handle.write("Extraction mode: `mean_pool`\n\n")
        handle.write("## Final-Layer Family Means\n\n")
        handle.write("### STS-B high vs mined STS-B antonym contrast\n\n")
        handle.write(pd.DataFrame(ant_rows).to_markdown(index=False))
        handle.write("\n\n")
        handle.write("### AG News original vs scrambled\n\n")
        handle.write(pd.DataFrame(scr_rows).to_markdown(index=False))
        handle.write("\n\n")
        handle.write("## Final-Layer Pair Distances\n\n")
        handle.write("### STS-B smoke pairs\n\n")
        handle.write(
            ant_pair_final.assign(
                raw_cosine_similarity=lambda df: df.apply(
                    lambda row: 1.0 - float(row["distance"]) if row["metric"] == "raw_cosine" else None,
                    axis=1,
                )
            )[
                ["pair_group", "pair_id", "metric", "distance", "raw_cosine_similarity"]
            ].to_markdown(index=False)
        )
        handle.write("\n\n")
        handle.write("### AG News scramble pairs\n\n")
        handle.write(
            scr_pair_final.assign(
                raw_cosine_similarity=lambda df: df.apply(
                    lambda row: 1.0 - float(row["distance"]) if row["metric"] == "raw_cosine" else None,
                    axis=1,
                )
            )[
                ["pair_id", "metric", "distance", "raw_cosine_similarity"]
            ].to_markdown(index=False)
        )
        handle.write("\n\n")
        handle.write("## Plots\n\n")
        for path in sorted(plot_dir.glob("*.png")):
            handle.write(f"- `{path}`\n")


def summarize_triplets(out_root: Path) -> None:
    triplet_dir = out_root / "stsb_triplets" / "gpt2_mean_pool"
    summary = pd.read_csv(triplet_dir / "layerwise_family_distance_summary.csv")
    pairs = pd.read_csv(triplet_dir / "layerwise_pair_distances_long.csv")
    manifest = pd.read_csv(triplet_dir / "pair_manifest.csv")
    prompts = load_jsonl(out_root / "stsb_triplets" / "prompts.jsonl")
    prompt_by_idx = {idx: row for idx, row in enumerate(prompts)}

    rows = summary[
        (summary["metric"] == "centered_cosine")
        & (summary["pair_scope"] == "designed_pairs")
    ].copy()
    plot_dir = out_root / "plots"
    fig, ax = plt.subplots(figsize=(8, 5))
    for pair_group, group in rows.groupby("pair_group", sort=True):
        group = group.sort_values("layer_index")
        ax.plot(group["layer_index"], group["mean"], marker="o", linewidth=2.0, label=pair_group)
    ax.set_xlabel("Layer index")
    ax.set_ylabel("mean centered cosine distance")
    ax.set_title("STS-B triplets: same meaning vs different meaning")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    plot_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_dir / "stsb_triplets_same_vs_different_mean_centered_cosine.png", dpi=220)
    plt.close(fig)

    pair_rows = pairs[
        (pairs["metric"] == "centered_cosine")
        & (pairs["pair_scope"] == "designed_pairs")
    ].copy()
    fig, ax = plt.subplots(figsize=(8, 5))
    for pair_id, group in pair_rows.groupby("pair_id", sort=True):
        group = group.sort_values("layer_index")
        line_style = "-" if pair_id.endswith("_same") else "--"
        ax.plot(group["layer_index"], group["distance"], alpha=0.65, linewidth=1.3, linestyle=line_style)
    ax.set_xlabel("Layer index")
    ax.set_ylabel("centered cosine distance")
    ax.set_title("STS-B triplets: per-pair same/different trajectories")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_dir / "stsb_triplets_per_pair_centered_cosine.png", dpi=220)
    plt.close(fig)

    pivot = pair_rows.pivot(index="pair_id", columns="layer_index", values="distance").round(3)
    means = rows.pivot(index="pair_group", columns="layer_index", values="mean").round(3)
    final_layer = int(pair_rows["layer_index"].max())
    final = pair_rows[pair_rows["layer_index"] == final_layer][["pair_id", "distance"]].copy()
    final["triplet_id"] = final["pair_id"].str.replace(r"_(same|different)$", "", regex=True)
    final["relation"] = final["pair_id"].str.extract(r"_(same|different)$")[0]
    final_wide = final.pivot(index="triplet_id", columns="relation", values="distance")
    final_wide["gap_different_minus_same"] = final_wide["different"] - final_wide["same"]
    final_wide = final_wide.round(3)

    prompt_rows = []
    for pair in manifest.itertuples(index=False):
        left = prompt_by_idx[int(pair.sample_idx_a)]
        right = prompt_by_idx[int(pair.sample_idx_b)]
        prompt_rows.append(
            {
                "pair_id": pair.pair_id,
                "pair_group": pair.pair_group,
                "anchor": left["text"],
                "partner": right["text"],
                "stsb_score": right.get("stsb_score", left.get("stsb_score")),
            }
        )

    with (out_root / "stsb_triplets_summary.md").open("w", encoding="utf-8") as handle:
        handle.write("# STS-B Triplet Smoke Summary\n\n")
        handle.write("Model: `openai-community/gpt2`\n\n")
        handle.write("Extraction mode: `mean_pool`\n\n")
        handle.write("## Prompt Pairs\n\n")
        handle.write(pd.DataFrame(prompt_rows).to_markdown(index=False))
        handle.write("\n\n")
        handle.write("## Mean Centered Cosine By Layer\n\n")
        handle.write(means.to_markdown())
        handle.write("\n\n")
        handle.write("## Final-Layer Gap By Triplet\n\n")
        handle.write(final_wide.to_markdown())
        handle.write("\n\n")
        handle.write("## Per-Pair Centered Cosine By Layer\n\n")
        handle.write(pivot.to_markdown())
        handle.write("\n\n")
        handle.write("## Plots\n\n")
        handle.write(f"- `{plot_dir / 'stsb_triplets_same_vs_different_mean_centered_cosine.png'}`\n")
        handle.write(f"- `{plot_dir / 'stsb_triplets_per_pair_centered_cosine.png'}`\n")


def main() -> None:
    args = parse_args()
    if args.command == "build":
        build(args.out_root, args.count, args.seed)
    elif args.command == "build-triplets":
        build_triplets(args.out_root, args.count)
    elif args.command == "summarize":
        summarize(args.out_root)
    elif args.command == "summarize-triplets":
        summarize_triplets(args.out_root)


if __name__ == "__main__":
    main()
