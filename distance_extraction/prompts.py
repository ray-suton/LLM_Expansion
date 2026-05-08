"""Prompt loading and prompt-record normalization."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence


@dataclass(frozen=True)
class PromptRecord:
    """A prompt plus the metadata needed for pair construction."""

    sample_idx: int
    text: str
    metadata: Mapping[str, object]

    def get(self, key: str, default: object = None) -> object:
        if key == "text":
            return self.text
        return self.metadata.get(key, default)


def _record_from_obj(obj: object, sample_idx: int) -> PromptRecord | None:
    if isinstance(obj, str):
        text = obj.strip()
        if not text:
            return None
        return PromptRecord(sample_idx=sample_idx, text=text, metadata={})
    if not isinstance(obj, dict):
        return None
    text = obj.get("text") or obj.get("prompt") or obj.get("content")
    if not isinstance(text, str) or not text.strip():
        return None
    metadata = dict(obj)
    metadata.pop("text", None)
    return PromptRecord(sample_idx=sample_idx, text=text, metadata=metadata)


def load_prompt_records(path: str | Path) -> list[PromptRecord]:
    """Load .txt, .jsonl, or newline-delimited JSON prompt records."""

    prompt_path = Path(path)
    if not prompt_path.exists():
        raise FileNotFoundError(prompt_path)

    records: list[PromptRecord] = []
    if prompt_path.suffix.lower() == ".txt":
        with prompt_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                text = line.rstrip("\n")
                record = _record_from_obj(text, len(records))
                if record is not None:
                    records.append(record)
    elif prompt_path.suffix.lower() in {".jsonl", ".json"}:
        with prompt_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = _record_from_obj(json.loads(line), len(records))
                if record is not None:
                    records.append(record)
    else:
        raise ValueError(f"Unsupported prompt file suffix: {prompt_path.suffix}")

    if not records:
        raise ValueError(f"No prompts found in {prompt_path}")
    return records


def reindex_prompt_records(records: Sequence[PromptRecord]) -> list[PromptRecord]:
    """Assign contiguous sample indices after filtering or subsampling."""

    return [
        PromptRecord(sample_idx=idx, text=record.text, metadata=dict(record.metadata))
        for idx, record in enumerate(records)
    ]


def subsample_prompt_records(
    records: Sequence[PromptRecord],
    max_prompts: int | None,
    seed: int,
) -> list[PromptRecord]:
    """Deterministically subsample records while preserving original order."""

    selected = list(records)
    if max_prompts is not None and len(selected) > max_prompts:
        rng = random.Random(seed)
        indices = list(range(len(selected)))
        rng.shuffle(indices)
        selected = [selected[idx] for idx in sorted(indices[:max_prompts])]
    return reindex_prompt_records(selected)

