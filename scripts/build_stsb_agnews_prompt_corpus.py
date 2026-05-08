#!/usr/bin/env python3
"""Build a dataset-grounded prompt corpus from STS-B, AG News, MIND, and word controls.

The output keeps the same pair-oriented JSONL contract used by
distance_extraction: each prompt is one point, metadata defines designed pairs
where they exist, and random-control pools declare their analysis-time pairing
constraints.
"""

from __future__ import annotations

import argparse
import html
import itertools
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class StsbCandidate:
    row_index: int
    source_index: object
    sentence1: str
    sentence2: str
    score: float


@dataclass(frozen=True)
class AgNewsArticle:
    row_index: int
    text: str
    label_id: object
    label_name: str


@dataclass(frozen=True)
class MindNewsArticle:
    row_index: int
    news_id: str
    text: str
    category: str
    subcategory: str


@dataclass(frozen=True)
class WordSimilarityPair:
    row_index: int
    word1: str
    word2: str
    score: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="prompt_suites/external_prompt_suite_stsb_agnews_words_512.jsonl")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pairs_per_family", type=int, default=32)
    parser.add_argument("--include_stsb_mid", action="store_true")
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--stsb_dataset", default="glue")
    parser.add_argument("--stsb_config", default="stsb")
    parser.add_argument("--stsb_split", default="train")
    parser.add_argument("--agnews_dataset", default="ag_news")
    parser.add_argument("--agnews_config", default=None)
    parser.add_argument("--agnews_split", default="train")
    parser.add_argument("--mind_dataset", default="xye804/MIND")
    parser.add_argument("--mind_news_filename", default="news.tsv")
    parser.add_argument("--mind_news_tsv", default=None)
    parser.add_argument("--mind_category_count", type=int, default=64)
    parser.add_argument("--mind_same_category_pairs", type=int, default=32)
    parser.add_argument("--agnews_random_prompts", type=int, default=64)
    parser.add_argument("--word_dataset", default="Yuti/SimLex-999")
    parser.add_argument("--word_config", default=None)
    parser.add_argument("--word_split", default="train")
    parser.add_argument("--stsb_high_min", type=float, default=4.0)
    parser.add_argument("--stsb_mid_min", type=float, default=2.0)
    parser.add_argument("--stsb_mid_max", type=float, default=3.0)
    parser.add_argument("--stsb_low_max", type=float, default=1.5)
    parser.add_argument("--word_high_min", type=float, default=7.5)
    parser.add_argument("--word_low_max", type=float, default=2.0)
    parser.add_argument("--stsb_min_words", type=int, default=3)
    parser.add_argument("--stsb_max_words", type=int, default=80)
    parser.add_argument("--agnews_min_words", type=int, default=6)
    parser.add_argument("--agnews_max_words", type=int, default=120)
    parser.add_argument("--mind_min_words", type=int, default=6)
    parser.add_argument("--mind_max_words", type=int, default=120)
    parser.add_argument(
        "--max_gpt2_tokens",
        type=int,
        default=192,
        help="Drop candidate prompts above this GPT-2 token count; use 0 to disable.",
    )
    return parser.parse_args()


def normalize_text(text: object) -> str:
    unescaped = html.unescape(str(text).replace("\u00a0", " "))
    without_tags = re.sub(r"<[^>]+>", " ", unescaped)
    without_urls = re.sub(r"https?://\S+|www\.\S+", " ", without_tags)
    normalized = re.sub(r"\s+", " ", without_urls).strip()
    return normalized


def text_key(text: str) -> str:
    return normalize_text(text).casefold()


def word_count(text: str) -> int:
    return len(text.split())


def slugify(value: object) -> str:
    text = normalize_text(value).casefold()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text or "unknown"


def load_dataset_split(dataset_name: str, config: str | None, split: str, cache_dir: str | None):
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The Hugging Face datasets package is required. Install it in .venv or provide a cached environment."
        ) from exc

    kwargs = {"split": split}
    if cache_dir is not None:
        kwargs["cache_dir"] = cache_dir
    if config:
        return load_dataset(dataset_name, config, **kwargs)
    return load_dataset(dataset_name, **kwargs)


def resolve_mind_news_tsv(args: argparse.Namespace) -> Path:
    if args.mind_news_tsv:
        return Path(args.mind_news_tsv)
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "The huggingface_hub package is required to resolve the MIND news.tsv file."
        ) from exc
    return Path(
        hf_hub_download(
            repo_id=args.mind_dataset,
            filename=args.mind_news_filename,
            repo_type="dataset",
            cache_dir=args.cache_dir,
        )
    )


def load_tokenizer(max_gpt2_tokens: int):
    if max_gpt2_tokens <= 0:
        return None
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("openai-community/gpt2")


def token_count_ok(text: str, tokenizer: object | None, max_tokens: int) -> bool:
    if tokenizer is None or max_tokens <= 0:
        return True
    return len(tokenizer(text).input_ids) <= max_tokens


def source_index(row: object, fallback: int) -> object:
    if isinstance(row, dict):
        for key in ("idx", "id", "index"):
            if key in row:
                return row[key]
    return fallback


def candidate_in_word_range(sentence1: str, sentence2: str, min_words: int, max_words: int) -> bool:
    counts = [word_count(sentence1), word_count(sentence2)]
    return all(min_words <= count <= max_words for count in counts)


def load_stsb_candidates(dataset: Iterable[dict[str, object]], min_words: int, max_words: int) -> list[StsbCandidate]:
    candidates: list[StsbCandidate] = []
    for row_index, row in enumerate(dataset):
        sentence1 = normalize_text(row.get("sentence1", ""))
        sentence2 = normalize_text(row.get("sentence2", ""))
        if not sentence1 or not sentence2 or text_key(sentence1) == text_key(sentence2):
            continue
        if not candidate_in_word_range(sentence1, sentence2, min_words, max_words):
            continue
        try:
            score = float(row["label"])
        except (KeyError, TypeError, ValueError):
            continue
        candidates.append(
            StsbCandidate(
                row_index=row_index,
                source_index=source_index(row, row_index),
                sentence1=sentence1,
                sentence2=sentence2,
                score=score,
            )
        )
    return candidates


def score_in_range(candidate: StsbCandidate, lower: float, upper: float) -> bool:
    return lower <= candidate.score <= upper


def select_stsb_pairs(
    candidates: Sequence[StsbCandidate],
    *,
    pair_group: str,
    lower: float,
    upper: float,
    pairs_per_family: int,
    used_texts: set[str],
    rng: random.Random,
) -> list[StsbCandidate]:
    pool = [candidate for candidate in candidates if score_in_range(candidate, lower, upper)]
    rng.shuffle(pool)
    selected: list[StsbCandidate] = []
    for candidate in pool:
        keys = {text_key(candidate.sentence1), text_key(candidate.sentence2)}
        if keys & used_texts:
            continue
        selected.append(candidate)
        used_texts.update(keys)
        if len(selected) == pairs_per_family:
            return selected
    raise ValueError(
        f"{pair_group} only had {len(selected)} usable unique pairs after filtering; "
        f"requested {pairs_per_family}"
    )


def make_base_row(
    *,
    row_id: str,
    text: str,
    cohort: str,
    pair_group: str,
    pair_family: str,
    pair_kind: str,
    designed_pair_id: str,
    item_index_in_pair: int,
    category: str,
    macro_domain: str,
    source_dataset: str,
    source_split: str,
    extra: dict[str, object],
) -> dict[str, object]:
    row = {
        "id": row_id,
        "text": text,
        "cohort": cohort,
        "pair_group": pair_group,
        "pair_family": pair_family,
        "pair_kind": pair_kind,
        "pair_selection": "designed",
        "designed_pair_id": designed_pair_id,
        "item_index_in_pair": item_index_in_pair,
        "category": category,
        "macro_domain": macro_domain,
        "source_dataset": source_dataset,
        "source_split": source_split,
        "word_count": word_count(text),
    }
    row.update(extra)
    return row


def make_sampled_row(
    *,
    row_id: str,
    text: str,
    cohort: str,
    pair_group: str,
    pair_family: str,
    pair_kind: str,
    macro_domain: str,
    category: str,
    source_dataset: str,
    source_split: str,
    sampled_pair_count: int,
    sample_constraint: str | None,
    extra: dict[str, object],
    pair_summary_policy: str = "",
) -> dict[str, object]:
    row = {
        "id": row_id,
        "text": text,
        "cohort": cohort,
        "pair_group": pair_group,
        "pair_family": pair_family,
        "pair_kind": pair_kind,
        "pair_selection": "sampled",
        "sampled_pair_count": sampled_pair_count,
        "sample_constraint": sample_constraint or "",
        "pair_summary_policy": pair_summary_policy,
        "category": category,
        "macro_domain": macro_domain,
        "source_dataset": source_dataset,
        "source_split": source_split,
        "word_count": word_count(text),
    }
    row.update(extra)
    return row


def make_sampled_word_row(
    *,
    row_id: str,
    text: str,
    category: str,
    source_dataset: str,
    source_split: str,
    sampled_pair_count: int,
    extra: dict[str, object],
) -> dict[str, object]:
    return make_sampled_row(
        row_id=row_id,
        text=text,
        cohort="word_random",
        pair_group="word_random",
        pair_family="word",
        pair_kind="random",
        macro_domain="lexical_control",
        category=category,
        source_dataset=source_dataset,
        source_split=source_split,
        sampled_pair_count=0,
        sample_constraint="category_disjoint",
        pair_summary_policy="exact_constrained_all_pairs",
        extra=extra,
    )


def stsb_rows(
    candidates: Sequence[StsbCandidate],
    *,
    args: argparse.Namespace,
    rng: random.Random,
    used_texts: set[str],
) -> list[dict[str, object]]:
    specs = [
        ("stsb_high_similarity", "high_similarity", args.stsb_high_min, 5.0),
        ("stsb_low_similarity", "low_similarity", 0.0, args.stsb_low_max),
    ]
    if args.include_stsb_mid:
        specs.insert(1, ("stsb_mid_similarity", "mid_similarity", args.stsb_mid_min, args.stsb_mid_max))
    selected_by_group: dict[str, list[StsbCandidate]] = {}
    selection_order = sorted(
        specs,
        key=lambda spec: sum(1 for candidate in candidates if score_in_range(candidate, spec[2], spec[3])),
    )
    for pair_group, score_bin, lower, upper in selection_order:
        selected_by_group[pair_group] = select_stsb_pairs(
            candidates,
            pair_group=pair_group,
            lower=lower,
            upper=upper,
            pairs_per_family=args.pairs_per_family,
            used_texts=used_texts,
            rng=rng,
        )

    rows: list[dict[str, object]] = []
    for pair_group, score_bin, lower, upper in specs:
        for pair_idx, candidate in enumerate(selected_by_group[pair_group]):
            pair_id = f"{pair_group}_{pair_idx:03d}"
            for item_index, (side, text) in enumerate(
                [("sentence1", candidate.sentence1), ("sentence2", candidate.sentence2)]
            ):
                rows.append(
                    make_base_row(
                        row_id=f"{pair_id}_{side}",
                        text=text,
                        cohort=pair_group,
                        pair_group=pair_group,
                        pair_family="stsb_sentence_pair",
                        pair_kind=score_bin,
                        designed_pair_id=pair_id,
                        item_index_in_pair=item_index,
                        category=score_bin,
                        macro_domain="semantic_similarity",
                        source_dataset="stsb",
                        source_split=args.stsb_split,
                        extra={
                            "source_row_index": candidate.row_index,
                            "source_index": candidate.source_index,
                            "source_side": side,
                            "stsb_score": round(candidate.score, 4),
                            "stsb_score_min": lower,
                            "stsb_score_max": upper,
                            "pair_category": score_bin,
                        },
                    )
                )
    return rows


def label_name_from_dataset(dataset: object, label: object) -> str:
    try:
        names = dataset.features["label"].names
        return slugify(names[int(label)])
    except Exception:
        return slugify(label)


def load_ag_news_articles(
    dataset: object,
    min_words: int,
    max_words: int,
    tokenizer: object | None,
    max_tokens: int,
) -> dict[str, list[AgNewsArticle]]:
    by_label: dict[str, list[AgNewsArticle]] = defaultdict(list)
    for row_index, row in enumerate(dataset):
        text = normalize_text(row.get("text", ""))
        if not text:
            continue
        count = word_count(text)
        if count < min_words or count > max_words:
            continue
        if not token_count_ok(text, tokenizer, max_tokens):
            continue
        label_id = row.get("label", "unknown")
        label_name = label_name_from_dataset(dataset, label_id)
        by_label[label_name].append(
            AgNewsArticle(row_index=row_index, text=text, label_id=label_id, label_name=label_name)
        )
    return dict(sorted(by_label.items()))


def load_mind_news_articles(
    news_tsv: Path,
    *,
    min_words: int,
    max_words: int,
    tokenizer: object | None,
    max_tokens: int,
) -> dict[str, list[MindNewsArticle]]:
    by_subcategory: dict[str, list[MindNewsArticle]] = defaultdict(list)
    with news_tsv.open("r", encoding="utf-8", newline="") as handle:
        for row_index, raw_line in enumerate(handle):
            parts = raw_line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            news_id, category, subcategory, title, abstract = parts[:5]
            category_slug = slugify(category)
            subcategory_slug = slugify(subcategory)
            text = normalize_text(f"{title}. {abstract}" if abstract else title)
            if not text or not subcategory_slug:
                continue
            count = word_count(text)
            if count < min_words or count > max_words:
                continue
            if not token_count_ok(text, tokenizer, max_tokens):
                continue
            by_subcategory[subcategory_slug].append(
                MindNewsArticle(
                    row_index=row_index,
                    news_id=normalize_text(news_id),
                    text=text,
                    category=category_slug,
                    subcategory=subcategory_slug,
                )
            )
    return dict(sorted(by_subcategory.items()))


def take_article(label: str, by_label: dict[str, list[AgNewsArticle]], used_texts: set[str]) -> AgNewsArticle:
    for article in by_label[label]:
        if text_key(article.text) in used_texts:
            continue
        used_texts.add(text_key(article.text))
        return article
    raise ValueError(f"No unused AG News article left for label {label}")


def balanced_same_topic_pairs(
    by_label: dict[str, list[AgNewsArticle]],
    labels: Sequence[str],
    pairs_per_family: int,
    used_texts: set[str],
) -> list[tuple[AgNewsArticle, AgNewsArticle]]:
    pairs: list[tuple[AgNewsArticle, AgNewsArticle]] = []
    for pair_idx in range(pairs_per_family):
        label = labels[pair_idx % len(labels)]
        pairs.append((take_article(label, by_label, used_texts), take_article(label, by_label, used_texts)))
    return pairs


def balanced_cross_topic_pairs(
    by_label: dict[str, list[AgNewsArticle]],
    labels: Sequence[str],
    pairs_per_family: int,
    used_texts: set[str],
) -> list[tuple[AgNewsArticle, AgNewsArticle]]:
    label_pairs = list(itertools.combinations(labels, 2))
    pairs: list[tuple[AgNewsArticle, AgNewsArticle]] = []
    for pair_idx in range(pairs_per_family):
        left_label, right_label = label_pairs[pair_idx % len(label_pairs)]
        pairs.append(
            (
                take_article(left_label, by_label, used_texts),
                take_article(right_label, by_label, used_texts),
            )
        )
    return pairs


def balanced_article_pool(
    by_label: dict[str, list[AgNewsArticle]],
    labels: Sequence[str],
    *,
    rows_per_family: int,
    used_texts: set[str],
) -> list[AgNewsArticle]:
    """Select a label-balanced article pool for sampled-pair controls."""

    articles: list[AgNewsArticle] = []
    for row_idx in range(rows_per_family):
        label = labels[row_idx % len(labels)]
        articles.append(take_article(label, by_label, used_texts))
    return articles


def select_mind_subcategory_articles(
    by_subcategory: dict[str, list[MindNewsArticle]],
    *,
    category_count: int,
    used_texts: set[str],
    rng: random.Random,
) -> list[MindNewsArticle]:
    for articles in by_subcategory.values():
        rng.shuffle(articles)
    eligible = sorted(
        ((subcategory, len(articles)) for subcategory, articles in by_subcategory.items()),
        key=lambda item: (-item[1], item[0]),
    )
    selected: list[MindNewsArticle] = []
    for subcategory, _count in eligible:
        for article in by_subcategory[subcategory]:
            key = text_key(article.text)
            if key in used_texts:
                continue
            selected.append(article)
            used_texts.add(key)
            break
        if len(selected) == category_count:
            return selected
    raise ValueError(
        f"Only found {len(selected)} usable MIND subcategories; requested {category_count}"
    )


def select_mind_same_category_pairs(
    by_subcategory: dict[str, list[MindNewsArticle]],
    *,
    pair_count: int,
    used_texts: set[str],
    rng: random.Random,
) -> list[tuple[MindNewsArticle, MindNewsArticle]]:
    for articles in by_subcategory.values():
        rng.shuffle(articles)
    eligible = sorted(
        ((subcategory, len(articles)) for subcategory, articles in by_subcategory.items()),
        key=lambda item: (-item[1], item[0]),
    )
    selected: list[tuple[MindNewsArticle, MindNewsArticle]] = []
    for subcategory, _count in eligible:
        unused: list[MindNewsArticle] = []
        for article in by_subcategory[subcategory]:
            if text_key(article.text) in used_texts:
                continue
            unused.append(article)
            if len(unused) == 2:
                break
        if len(unused) < 2:
            continue
        left, right = unused
        used_texts.update({text_key(left.text), text_key(right.text)})
        selected.append((left, right))
        if len(selected) == pair_count:
            return selected
    raise ValueError(
        f"Only found {len(selected)} MIND subcategories with two usable articles; requested {pair_count}"
    )


def mind_same_category_rows(
    by_subcategory: dict[str, list[MindNewsArticle]],
    *,
    args: argparse.Namespace,
    rng: random.Random,
    used_texts: set[str],
) -> list[dict[str, object]]:
    pairs = select_mind_same_category_pairs(
        by_subcategory,
        pair_count=args.mind_same_category_pairs,
        used_texts=used_texts,
        rng=rng,
    )
    rows: list[dict[str, object]] = []
    for pair_idx, (left, right) in enumerate(pairs):
        pair_id = f"mind_news_same_category_{pair_idx:03d}"
        if left.subcategory != right.subcategory:
            raise ValueError(f"{pair_id} mixed MIND subcategories: {left.subcategory}, {right.subcategory}")
        for item_index, article in enumerate([left, right]):
            rows.append(
                make_base_row(
                    row_id=f"{pair_id}_{item_index}",
                    text=article.text,
                    cohort="mind_news_same_category",
                    pair_group="mind_news_same_category",
                    pair_family="mind_news_subcategory_pair",
                    pair_kind="same_category",
                    designed_pair_id=pair_id,
                    item_index_in_pair=item_index,
                    category=article.subcategory,
                    macro_domain=article.category,
                    source_dataset="mind",
                    source_split="train",
                    extra={
                        "source_row_index": article.row_index,
                        "source_index": article.news_id,
                        "source_label": article.subcategory,
                        "source_top_category": article.category,
                        "source_subcategory": article.subcategory,
                        "pair_category": article.subcategory,
                        "sampling_policy": "two_articles_per_mind_subcategory_designed_pairs",
                    },
                )
            )
    return rows


def mind_random_rows(
    by_subcategory: dict[str, list[MindNewsArticle]],
    *,
    args: argparse.Namespace,
    rng: random.Random,
    used_texts: set[str],
) -> list[dict[str, object]]:
    selected = select_mind_subcategory_articles(
        by_subcategory,
        category_count=args.mind_category_count,
        used_texts=used_texts,
        rng=rng,
    )
    rows: list[dict[str, object]] = []
    for row_idx, article in enumerate(selected):
        rows.append(
            make_sampled_row(
                row_id=f"mind_news_random_64_category_{row_idx:03d}",
                text=article.text,
                cohort="mind_news_random_64_category",
                pair_group="mind_news_random_64_category",
                pair_family="mind_news_subcategory_pool",
                pair_kind="random_64_category",
                macro_domain=article.category,
                category=article.subcategory,
                source_dataset="mind",
                source_split="train",
                sampled_pair_count=0,
                sample_constraint="category_disjoint",
                pair_summary_policy="exact_constrained_all_pairs",
                extra={
                    "source_row_index": article.row_index,
                    "source_index": article.news_id,
                    "source_label": article.subcategory,
                    "source_top_category": article.category,
                    "source_subcategory": article.subcategory,
                    "pair_category": "mind_64_subcategory_random",
                    "sampling_policy": "one_article_per_mind_subcategory_exact_cross_category_pool",
                },
            )
        )
    return rows


def ag_news_rows(
    by_label: dict[str, list[AgNewsArticle]],
    *,
    args: argparse.Namespace,
    rng: random.Random,
    used_texts: set[str],
) -> list[dict[str, object]]:
    labels = sorted(by_label)
    if len(labels) < 2:
        raise ValueError(f"AG News needs at least two labels; found {labels}")
    for articles in by_label.values():
        rng.shuffle(articles)

    specs = [
        ("ag_news_same_topic", "same_topic", balanced_same_topic_pairs(by_label, labels, args.pairs_per_family, used_texts)),
        ("ag_news_cross_topic", "cross_topic", balanced_cross_topic_pairs(by_label, labels, args.pairs_per_family, used_texts)),
    ]
    rows: list[dict[str, object]] = []
    for pair_group, pair_kind, pairs in specs:
        for pair_idx, (left, right) in enumerate(pairs):
            pair_id = f"{pair_group}_{pair_idx:03d}"
            pair_category = (
                left.label_name if left.label_name == right.label_name else f"{left.label_name}_vs_{right.label_name}"
            )
            for item_index, article in enumerate([left, right]):
                rows.append(
                    make_base_row(
                        row_id=f"{pair_id}_{item_index}",
                        text=article.text,
                        cohort=pair_group,
                        pair_group=pair_group,
                        pair_family="ag_news_article_pair",
                        pair_kind=pair_kind,
                        designed_pair_id=pair_id,
                        item_index_in_pair=item_index,
                        category=article.label_name,
                        macro_domain="news_topic",
                        source_dataset="ag_news",
                        source_split=args.agnews_split,
                        extra={
                            "source_row_index": article.row_index,
                            "source_index": article.row_index,
                            "source_label_id": article.label_id,
                            "source_label": article.label_name,
                            "pair_category": pair_category,
                        },
                    )
                )

    if args.agnews_random_prompts % len(labels) != 0:
        raise ValueError(
            f"agnews_random_prompts={args.agnews_random_prompts} must be divisible by "
            f"the number of AG News labels ({len(labels)})"
        )
    random_pool = balanced_article_pool(
        by_label,
        labels,
        rows_per_family=args.agnews_random_prompts,
        used_texts=used_texts,
    )
    prompts_per_label = args.agnews_random_prompts // len(labels)
    for row_idx, article in enumerate(random_pool):
        rows.append(
            make_sampled_row(
                row_id=f"ag_news_random_64_stratified_{row_idx:03d}",
                text=article.text,
                cohort="ag_news_random_64_stratified",
                pair_group="ag_news_random_64_stratified",
                pair_family="ag_news_stratified_article_pool",
                pair_kind="random_64_stratified",
                macro_domain="news_topic",
                category=article.label_name,
                source_dataset="ag_news",
                source_split=args.agnews_split,
                sampled_pair_count=0,
                sample_constraint=None,
                pair_summary_policy="exact_constrained_all_pairs",
                extra={
                    "source_row_index": article.row_index,
                    "source_index": article.row_index,
                    "source_label_id": article.label_id,
                    "source_label": article.label_name,
                    "pair_category": "ag_news_random_64_stratified",
                    "sampling_policy": (
                        f"stratified_{prompts_per_label}_per_ag_news_label_exact_all_pairs"
                    ),
                },
            )
        )

    return rows


def first_present(row: dict[str, object], names: Sequence[str]) -> object | None:
    for name in names:
        if name in row:
            return row[name]
    return None


def clean_single_word(value: object) -> str:
    text = normalize_text(value).casefold()
    text = re.sub(r"[^a-z]+", "", text)
    return text if text and text.isalpha() else ""


def load_word_similarity_pairs(dataset: Iterable[dict[str, object]]) -> list[WordSimilarityPair]:
    pairs: list[WordSimilarityPair] = []
    for row_index, row in enumerate(dataset):
        if not isinstance(row, dict):
            continue
        left = clean_single_word(first_present(row, ("word1", "Word 1", "word_1", "term1", "term_1")))
        right = clean_single_word(first_present(row, ("word2", "Word 2", "word_2", "term2", "term_2")))
        score_value = first_present(row, ("similarity", "Similarity", "score", "Human (Mean)", "human_mean"))
        if not left or not right or left == right:
            continue
        try:
            score = float(score_value)
        except (TypeError, ValueError):
            continue
        pairs.append(WordSimilarityPair(row_index=row_index, word1=left, word2=right, score=score))
    return pairs


def take_similarity_pair(
    pairs: Sequence[WordSimilarityPair],
    *,
    used_texts: set[str],
) -> WordSimilarityPair | None:
    for pair in pairs:
        keys = {text_key(pair.word1), text_key(pair.word2)}
        if keys & used_texts:
            continue
        used_texts.update(keys)
        return pair
    return None


def word_source_name(args: argparse.Namespace) -> str:
    return slugify(str(args.word_dataset).split("/")[-1])


def word_similarity_rows(
    pairs: Sequence[WordSimilarityPair],
    *,
    args: argparse.Namespace,
    rng: random.Random,
    used_texts: set[str],
) -> list[dict[str, object]]:
    high_pairs = [pair for pair in pairs if pair.score >= args.word_high_min]
    low_pairs = [pair for pair in pairs if pair.score <= args.word_low_max]
    rng.shuffle(high_pairs)
    rng.shuffle(low_pairs)

    rows: list[dict[str, object]] = []
    source_name = word_source_name(args)

    for row_idx in range(32):
        pair = take_similarity_pair(low_pairs, used_texts=used_texts)
        if pair is None:
            raise ValueError("Not enough unique low-similarity word pairs for word_random")
        word = rng.choice([pair.word1, pair.word2])
        other_word = pair.word2 if word == pair.word1 else pair.word1
        category = f"{source_name}_low_{pair.row_index:03d}_{row_idx:03d}"
        rows.append(
            make_sampled_word_row(
                row_id=f"word_random_{row_idx:03d}",
                text=word,
                category=category,
                source_dataset=source_name,
                source_split=args.word_split,
                sampled_pair_count=16,
                extra={
                    "source_row_index": pair.row_index,
                    "source_word_pair": f"{pair.word1}|{pair.word2}",
                    "source_counterpart_word": other_word,
                    "word_similarity_score": round(pair.score, 4),
                    "word_similarity_score_max": args.word_low_max,
                    "source_label": category,
                    "pair_category": category,
                    "word_label_policy": "one_word_from_low_similarity_pair",
                },
            )
        )

    for pair_idx in range(16):
        pair = take_similarity_pair(high_pairs, used_texts=used_texts)
        if pair is None:
            raise ValueError("Not enough unique high-similarity word pairs for word_correlated")
        pair_id = f"word_correlated_{pair_idx:03d}"
        category = f"{source_name}_high_{pair.row_index:03d}"
        for item_idx, word in enumerate([pair.word1, pair.word2]):
            rows.append(
                make_base_row(
                    row_id=f"{pair_id}_{item_idx}",
                    text=word,
                    cohort="word_correlated",
                    pair_group="word_correlated",
                    pair_family="word_similarity",
                    pair_kind="correlated",
                    designed_pair_id=pair_id,
                    item_index_in_pair=item_idx,
                    category=category,
                    macro_domain="lexical_control",
                    source_dataset=source_name,
                    source_split=args.word_split,
                    extra={
                        "source_row_index": pair.row_index,
                        "source_word_pair": f"{pair.word1}|{pair.word2}",
                        "word_similarity_score": round(pair.score, 4),
                        "word_similarity_score_min": args.word_high_min,
                        "source_label": category,
                        "pair_category": category,
                        "word_label_policy": "two_words_from_high_similarity_pair",
                    },
                )
            )
    return rows


def validate_rows(rows: Sequence[dict[str, object]], args: argparse.Namespace) -> None:
    expected_groups = {
        "stsb_high_similarity": args.pairs_per_family * 2,
        "stsb_low_similarity": args.pairs_per_family * 2,
        "ag_news_same_topic": args.pairs_per_family * 2,
        "ag_news_cross_topic": args.pairs_per_family * 2,
        "ag_news_random_64_stratified": args.agnews_random_prompts,
        "mind_news_same_category": args.mind_same_category_pairs * 2,
        "mind_news_random_64_category": args.mind_category_count,
        "word_random": 32,
        "word_correlated": 32,
    }
    if args.include_stsb_mid:
        expected_groups["stsb_mid_similarity"] = args.pairs_per_family * 2
    group_counts = Counter(str(row["pair_group"]) for row in rows)
    if dict(group_counts) != expected_groups:
        raise ValueError(f"Unexpected pair-group counts: {dict(group_counts)}")

    ids = [str(row["id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Prompt ids are not unique")

    texts = [text_key(str(row["text"])) for row in rows]
    if len(texts) != len(set(texts)):
        raise ValueError("Prompt texts are not unique after normalization")

    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        if str(row.get("pair_selection")) == "designed":
            grouped[str(row["designed_pair_id"])].append(dict(row))
    designed_rows = [row for row in rows if str(row.get("pair_selection")) == "designed"]
    if len(grouped) != len(designed_rows) // 2:
        raise ValueError(f"Expected {len(designed_rows) // 2} designed pairs, found {len(grouped)}")

    for pair_id, pair_rows in grouped.items():
        if len(pair_rows) != 2:
            raise ValueError(f"{pair_id} expected 2 rows, found {len(pair_rows)}")
        group = str(pair_rows[0]["pair_group"])
        categories = {str(row["category"]) for row in pair_rows}
        if group == "ag_news_same_topic" and len(categories) != 1:
            raise ValueError(f"{pair_id} should be same-topic, found categories {categories}")
        if group == "ag_news_cross_topic" and len(categories) != 2:
            raise ValueError(f"{pair_id} should be cross-topic, found categories {categories}")
        if group == "mind_news_same_category" and len(categories) != 1:
            raise ValueError(f"{pair_id} should be same-MIND-category, found categories {categories}")
        if group == "word_correlated" and len(categories) != 1:
            raise ValueError(f"{pair_id} should contain two words from the same label, found {categories}")

    word_pair_labels = [
        str(pair_rows[0]["category"])
        for pair_rows in grouped.values()
        if str(pair_rows[0]["pair_group"]) == "word_correlated"
    ]
    if len(word_pair_labels) != len(set(word_pair_labels)):
        raise ValueError("word_correlated pairs must not reuse labels")
    word_random_labels = [str(row["category"]) for row in rows if str(row["pair_group"]) == "word_random"]
    if len(word_random_labels) != len(set(word_random_labels)):
        raise ValueError("word_random rows must not reuse labels")

    ag_random_rows = [
        row for row in rows if str(row["pair_group"]) == "ag_news_random_64_stratified"
    ]
    ag_random_counts = Counter(str(row["category"]) for row in ag_random_rows)
    if len(ag_random_counts) != 4 or len(set(ag_random_counts.values())) != 1:
        raise ValueError(
            "ag_news_random_64_stratified must contain a balanced sample across four AG News labels"
        )

    sampled_cross_rows = [
        row for row in rows if str(row["pair_group"]) == "mind_news_random_64_category"
    ]
    sampled_cross_counts = Counter(str(row["category"]) for row in sampled_cross_rows)
    if len(sampled_cross_counts) != args.mind_category_count or any(count != 1 for count in sampled_cross_counts.values()):
        raise ValueError(
            "mind_news_random_64_category must contain one prompt from each selected subcategory"
        )
    mind_same_rows = [
        row for row in rows if str(row["pair_group"]) == "mind_news_same_category"
    ]
    mind_same_counts = Counter(str(row["category"]) for row in mind_same_rows)
    if len(mind_same_counts) != args.mind_same_category_pairs or any(count != 2 for count in mind_same_counts.values()):
        raise ValueError("mind_news_same_category must contain two prompts from each selected subcategory")

    dirty_rows = [
        str(row["id"])
        for row in rows
        if re.search(r"<[^>]+>|&(?:lt|gt|amp|quot|apos|nbsp);", str(row["text"]), flags=re.IGNORECASE)
    ]
    if dirty_rows:
        raise ValueError(f"HTML artifacts remain in rows: {dirty_rows[:10]}")

    tokenizer = load_tokenizer(args.max_gpt2_tokens)
    too_long = [
        str(row["id"])
        for row in rows
        if not token_count_ok(str(row["text"]), tokenizer, args.max_gpt2_tokens)
    ]
    if too_long:
        raise ValueError(f"Rows exceed max_gpt2_tokens={args.max_gpt2_tokens}: {too_long[:10]}")


def build_rows(args: argparse.Namespace) -> list[dict[str, object]]:
    rng = random.Random(args.seed)
    used_texts: set[str] = set()

    stsb_dataset = load_dataset_split(args.stsb_dataset, args.stsb_config, args.stsb_split, args.cache_dir)
    agnews_dataset = load_dataset_split(args.agnews_dataset, args.agnews_config, args.agnews_split, args.cache_dir)
    word_dataset = load_dataset_split(args.word_dataset, args.word_config, args.word_split, args.cache_dir)
    tokenizer = load_tokenizer(args.max_gpt2_tokens)
    mind_news_tsv = resolve_mind_news_tsv(args)

    stsb_candidates = load_stsb_candidates(stsb_dataset, args.stsb_min_words, args.stsb_max_words)
    agnews_by_label = load_ag_news_articles(
        agnews_dataset,
        args.agnews_min_words,
        args.agnews_max_words,
        tokenizer,
        args.max_gpt2_tokens,
    )
    mind_by_subcategory = load_mind_news_articles(
        mind_news_tsv,
        min_words=args.mind_min_words,
        max_words=args.mind_max_words,
        tokenizer=tokenizer,
        max_tokens=args.max_gpt2_tokens,
    )
    word_similarity_pairs = load_word_similarity_pairs(word_dataset)

    rows = stsb_rows(stsb_candidates, args=args, rng=rng, used_texts=used_texts)
    rows.extend(ag_news_rows(agnews_by_label, args=args, rng=rng, used_texts=used_texts))
    rows.extend(word_similarity_rows(word_similarity_pairs, args=args, rng=rng, used_texts=used_texts))
    rows.extend(mind_same_category_rows(mind_by_subcategory, args=args, rng=rng, used_texts=used_texts))
    rows.extend(mind_random_rows(mind_by_subcategory, args=args, rng=rng, used_texts=used_texts))
    validate_rows(rows, args)
    return rows


def main() -> None:
    args = parse_args()
    rows = build_rows(args)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"wrote {len(rows)} prompts to {out_path}")
    print("pair_groups", dict(Counter(str(row["pair_group"]) for row in rows)))
    print("source_datasets", dict(Counter(str(row["source_dataset"]) for row in rows)))


if __name__ == "__main__":
    main()
