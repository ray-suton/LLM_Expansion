#!/usr/bin/env python3
"""Build a small meaningful-vs-unigram-random MIND smoke prompt suite."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path


WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="prompt_suites/external_prompt_suite_stsb_agnews_words_512.jsonl")
    parser.add_argument("--out", default="prompt_suites/mind_meaningful_vs_unigram_random_64.jsonl")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--source_group", default="mind_news_same_category")
    return parser.parse_args()


def words(text: str) -> list[str]:
    return [match.group(0).lower() for match in WORD_RE.finditer(text)]


def load_rows(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def looks_sentence_like(row: dict[str, object]) -> bool:
    text = str(row.get("text", ""))
    row_words = words(text)
    if not (10 <= len(row_words) <= 90):
        return False
    if not text:
        return False
    digit_fraction = sum(ch.isdigit() for ch in text) / len(text)
    if digit_fraction > 0.04:
        return False
    lowered = text.casefold()
    if "scores." in lowered or "prep football" in lowered:
        return False
    return True


def select_one_per_category(rows: list[dict[str, object]], count: int) -> list[dict[str, object]]:
    selected: list[dict[str, object]] = []
    seen_categories: set[str] = set()
    for row in rows:
        category = str(row.get("category", ""))
        if category in seen_categories or not looks_sentence_like(row):
            continue
        selected.append(row)
        seen_categories.add(category)
        if len(selected) == count:
            return selected
    raise ValueError(f"Only selected {len(selected)} rows; requested {count}")


def has_original_trigram(candidate: list[str], original: list[str]) -> bool:
    original_trigrams = {tuple(original[idx : idx + 3]) for idx in range(len(original) - 2)}
    return any(tuple(candidate[idx : idx + 3]) in original_trigrams for idx in range(len(candidate) - 2))


def max_repeat_fraction(candidate: list[str]) -> float:
    counts = Counter(candidate)
    return max(counts.values()) / len(candidate)


def multiset_overlap_fraction(candidate: list[str], original: list[str]) -> float:
    candidate_counts = Counter(candidate)
    original_counts = Counter(original)
    overlap = sum(min(candidate_counts[word], original_counts[word]) for word in candidate_counts)
    return overlap / max(1, len(candidate))


def sample_unigram_prompt(
    *,
    pool: list[str],
    original: list[str],
    rng: random.Random,
    max_attempts: int = 1000,
) -> list[str]:
    if not original:
        raise ValueError("Cannot match an empty prompt")
    length = len(original)
    for _ in range(max_attempts):
        candidate = [rng.choice(pool) for _ in range(length)]
        if candidate == original:
            continue
        if length >= 3 and has_original_trigram(candidate, original):
            continue
        if max_repeat_fraction(candidate) > 0.25:
            continue
        if multiset_overlap_fraction(candidate, original) > 0.35:
            continue
        return candidate
    raise RuntimeError("Could not sample a sufficiently disrupted unigram prompt")


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    source_path = Path(args.source)
    rows = [
        row for row in load_rows(source_path)
        if str(row.get("pair_group", "")) == args.source_group
    ]
    selected = select_one_per_category(rows, args.count)
    pool = [word for row in selected for word in words(str(row.get("text", "")))]
    if len(pool) < args.count:
        raise ValueError("Word pool is unexpectedly small")

    output_rows: list[dict[str, object]] = []
    used_random_texts: set[str] = set()
    for idx, row in enumerate(selected):
        match_id = f"mind_unigram_match_{idx:03d}"
        original_words = words(str(row["text"]))
        meaningful_id = f"mind_meaningful_32_{idx:03d}"
        random_id = f"mind_unigram_random_32_{idx:03d}"

        meaningful = dict(row)
        meaningful.update(
            {
                "id": meaningful_id,
                "cohort": "mind_meaningful_vs_unigram_random_smoke",
                "pair_group": "mind_meaningful_32",
                "pair_family": "mind_meaningful_prompt",
                "pair_kind": "meaningful",
                "pair_selection": "matched_construction_only",
                "designed_pair_id": match_id,
                "item_index_in_pair": 0,
                "match_id": match_id,
                "matched_condition": "meaningful",
                "sampling_policy": "one_mind_prompt_per_subcategory",
                "word_count": len(original_words),
            }
        )
        output_rows.append(meaningful)

        for _ in range(1000):
            random_words = sample_unigram_prompt(pool=pool, original=original_words, rng=rng)
            random_text = " ".join(random_words) + "."
            key = random_text.casefold()
            if key not in used_random_texts:
                used_random_texts.add(key)
                break
        else:
            raise RuntimeError("Could not create a unique random prompt")

        random_row = {
            "id": random_id,
            "text": random_text,
            "cohort": "mind_meaningful_vs_unigram_random_smoke",
            "pair_group": "mind_unigram_random_32",
            "pair_family": "mind_unigram_random_prompt",
            "pair_kind": "unigram_random",
            "pair_selection": "matched_construction_only",
            "designed_pair_id": match_id,
            "item_index_in_pair": 1,
            "match_id": match_id,
            "matched_condition": "unigram_random",
            "matched_to": meaningful_id,
            "category": str(row.get("category", "")),
            "macro_domain": str(row.get("macro_domain", "")),
            "source_dataset": "mind_unigram_pool_from_selected_prompts",
            "source_split": "derived",
            "source_prompt_id": str(row.get("id", "")),
            "word_count": len(random_words),
            "source_word_count": len(original_words),
            "sampling_policy": "length_matched_empirical_unigram_sampling",
            "unigram_pool_prompt_count": len(selected),
            "unigram_pool_token_count": len(pool),
        }
        output_rows.append(random_row)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for row in output_rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")

    print(json.dumps({
        "out": str(out_path),
        "rows": len(output_rows),
        "meaningful": args.count,
        "unigram_random": args.count,
        "word_pool_tokens": len(pool),
    }, indent=2))
    print("\nExample:")
    print("MEANINGFUL:", output_rows[0]["text"])
    print("RANDOM:", output_rows[1]["text"])


if __name__ == "__main__":
    main()
