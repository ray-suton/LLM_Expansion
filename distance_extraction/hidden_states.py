"""Hidden-state extraction from Hugging Face causal language models."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from distance_extraction.config import (
    EXTRACTION_MODE_DESCRIPTIONS,
    BlockComponent,
    DistanceRunConfig,
    ExtractionMode,
    LayerInfo,
)
from distance_extraction.prompts import PromptRecord, reindex_prompt_records


BLOCK_CONTAINER_CANDIDATES = (
    "model.layers",
    "model.decoder.layers",
    "transformer.h",
    "gpt_neox.layers",
)

COMPONENT_MODULE_CANDIDATES: dict[BlockComponent, tuple[str, ...]] = {
    "attention": ("self_attn", "attn", "attention"),
    "mlp": ("mlp", "feed_forward", "feedforward", "ffn"),
}


@dataclass(frozen=True)
class EncodedPromptSet:
    """Prompt records aligned with token lengths and one matrix per layer."""

    records: list[PromptRecord]
    lengths: np.ndarray
    layer_states: list[np.ndarray]
    layer_infos: list[LayerInfo]
    extraction_mode: ExtractionMode
    extraction_description: str


@dataclass(frozen=True)
class BlockComponentModule:
    block_index: int
    component: BlockComponent
    module: torch.nn.Module


def last_non_padding_positions(attention_mask: torch.Tensor) -> torch.Tensor:
    """Return the final non-padding token position for each row."""

    if attention_mask.ndim != 2:
        raise ValueError(f"Expected [batch, sequence] attention mask, got {tuple(attention_mask.shape)}")
    positions = torch.arange(attention_mask.shape[1], device=attention_mask.device)
    positions = positions.unsqueeze(0).expand_as(attention_mask)
    masked_positions = positions.masked_fill(attention_mask == 0, -1)
    last_pos = masked_positions.max(dim=1).values
    if bool((last_pos < 0).any()):
        raise ValueError("Cannot extract hidden states from an all-padding row")
    return last_pos


def pool_hidden_state(
    hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
    extraction_mode: ExtractionMode,
) -> torch.Tensor:
    """Reduce one layer's token states to one vector per prompt."""

    if hidden_state.ndim != 3:
        raise ValueError(f"Expected [batch, sequence, hidden] states, got {tuple(hidden_state.shape)}")
    if hidden_state.shape[:2] != attention_mask.shape:
        raise ValueError(
            "hidden_state and attention_mask must agree on batch and sequence dimensions: "
            f"{tuple(hidden_state.shape[:2])} != {tuple(attention_mask.shape)}"
        )

    if extraction_mode == "last_token":
        last_pos = last_non_padding_positions(attention_mask)
        batch_indices = torch.arange(hidden_state.shape[0], device=hidden_state.device)
        return hidden_state[batch_indices, last_pos, :]

    if extraction_mode == "mean_pool":
        mask = attention_mask.to(dtype=hidden_state.dtype, device=hidden_state.device).unsqueeze(-1)
        token_counts = mask.sum(dim=1)
        if bool((token_counts <= 0).any()):
            raise ValueError("Cannot mean-pool hidden states from an all-padding row")
        return (hidden_state * mask).sum(dim=1) / token_counts

    raise ValueError(f"Unsupported extraction mode: {extraction_mode}")


def _resolve_dotted_attr(root: object, dotted_path: str) -> object | None:
    current = root
    for part in dotted_path.split("."):
        current = getattr(current, part, None)
        if current is None:
            return None
    return current


def _module_sequence(value: object | None) -> list[torch.nn.Module]:
    if isinstance(value, torch.nn.ModuleList):
        return list(value)
    if isinstance(value, (list, tuple)) and all(isinstance(item, torch.nn.Module) for item in value):
        return list(value)
    return []


def _find_component_module(block: torch.nn.Module, component: BlockComponent) -> torch.nn.Module | None:
    for attr in COMPONENT_MODULE_CANDIDATES[component]:
        module = getattr(block, attr, None)
        if isinstance(module, torch.nn.Module):
            return module

    for name, module in block.named_children():
        lower = name.lower()
        if component == "attention" and ("attn" in lower or "attention" in lower):
            return module
        if component == "mlp" and (
            "mlp" in lower or "feed_forward" in lower or "feedforward" in lower or lower == "ffn"
        ):
            return module
    return None


def find_transformer_blocks(model: torch.nn.Module) -> list[torch.nn.Module]:
    """Find the ordered decoder block stack for common Hugging Face CausalLMs."""

    for path in BLOCK_CONTAINER_CANDIDATES:
        blocks = _module_sequence(_resolve_dotted_attr(model, path))
        if blocks:
            return blocks

    best: list[torch.nn.Module] = []
    for _, module in model.named_modules():
        blocks = _module_sequence(module)
        if not blocks or len(blocks) <= len(best):
            continue
        first = blocks[0]
        if _find_component_module(first, "attention") is not None and _find_component_module(first, "mlp") is not None:
            best = blocks
    return best


def find_block_component_modules(model: torch.nn.Module) -> list[BlockComponentModule]:
    blocks = find_transformer_blocks(model)
    modules: list[BlockComponentModule] = []
    for block_index, block in enumerate(blocks, start=1):
        for component in ("attention", "mlp"):
            module = _find_component_module(block, component)
            if module is not None:
                modules.append(
                    BlockComponentModule(
                        block_index=block_index,
                        component=component,
                        module=module,
                    )
                )
    return modules


def _first_tensor(value: object) -> torch.Tensor | None:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, dict):
        for item in value.values():
            tensor = _first_tensor(item)
            if tensor is not None:
                return tensor
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        for item in value:
            tensor = _first_tensor(item)
            if tensor is not None:
                return tensor
    return None


def detect_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def filter_encoded_prompt_set(
    encoded: EncodedPromptSet,
    exact_length: int | None,
    include_embedding: bool,
    include_final_transformer_output: bool,
) -> EncodedPromptSet:
    """Apply token-length and layer filters while keeping all arrays aligned."""

    records = encoded.records
    lengths = encoded.lengths
    layer_states = encoded.layer_states
    layer_infos = encoded.layer_infos

    if exact_length is not None:
        mask = lengths == exact_length
        if int(mask.sum()) < 2:
            raise ValueError(
                f"Only {int(mask.sum())} prompts matched exact length {exact_length}; need >= 2"
            )
        records = reindex_prompt_records([record for record, keep in zip(records, mask) if keep])
        lengths = lengths[mask].astype(np.int32, copy=False)
        layer_states = [state[mask] for state in layer_states]

    transformer_layer_indices = [
        info.layer_index
        for info in layer_infos
        if info.layer_type == "transformer"
    ]
    final_transformer_layer = max(transformer_layer_indices) if transformer_layer_indices else None

    keep_layers = []
    for idx, info in enumerate(layer_infos):
        if info.layer_type == "embedding" and not include_embedding:
            continue
        is_final_transformer = (
            info.layer_type == "transformer"
            and final_transformer_layer is not None
            and info.layer_index == final_transformer_layer
        )
        if is_final_transformer and not include_final_transformer_output:
            continue
        keep_layers.append(idx)

    return EncodedPromptSet(
        records=list(records),
        lengths=lengths,
        layer_states=[layer_states[idx] for idx in keep_layers],
        layer_infos=[layer_infos[idx] for idx in keep_layers],
        extraction_mode=encoded.extraction_mode,
        extraction_description=encoded.extraction_description,
    )


class HiddenStateExtractor:
    """Extract one prompt vector per requested model layer."""

    def __init__(self, config: DistanceRunConfig, random_init: bool = False) -> None:
        self.config = config
        self.device = detect_device(config.device)
        self.max_length = config.max_length

        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model,
            trust_remote_code=config.trust_remote_code,
        )
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                self.tokenizer.add_special_tokens({"pad_token": "<|pad|>"})

        if random_init:
            model_config = AutoConfig.from_pretrained(
                config.model,
                trust_remote_code=config.trust_remote_code,
            )
            self.model = AutoModelForCausalLM.from_config(
                model_config,
                trust_remote_code=config.trust_remote_code,
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                config.model,
                torch_dtype="auto",
                trust_remote_code=config.trust_remote_code,
            )
        self.model.eval()
        self.model.to(self.device)

        model_max = getattr(getattr(self.model, "config", None), "max_position_embeddings", None)
        if isinstance(model_max, int):
            self.max_length = min(self.max_length, model_max)

    @torch.inference_mode()
    def extract(self, records: Sequence[PromptRecord]) -> EncodedPromptSet:
        if not records:
            raise ValueError("No prompts to encode")

        set_seed(self.config.seed)
        normalized_records = reindex_prompt_records(records)
        prompts = [record.text for record in normalized_records]
        layer_chunks: list[list[np.ndarray]] | None = None
        component_chunks: dict[tuple[BlockComponent, int], list[np.ndarray]] = {}
        component_modules: list[BlockComponentModule] = []
        hook_handles: list[torch.utils.hooks.RemovableHandle] = []
        current_attention_mask: dict[str, torch.Tensor | None] = {"value": None}
        all_lengths: list[np.ndarray] = []

        if self.config.capture_block_components:
            component_modules = find_block_component_modules(self.model)
            if not component_modules:
                raise RuntimeError(
                    "Could not discover attention/MLP modules for block-component capture"
                )
            discovered = {module.component for module in component_modules}
            missing = {"attention", "mlp"} - discovered
            if missing:
                raise RuntimeError(f"Missing block component modules for: {sorted(missing)}")
            component_chunks = {
                (module.component, module.block_index): []
                for module in component_modules
            }

            def build_hook(component: BlockComponent, block_index: int):
                def hook(_module, _inputs, output) -> None:
                    mask = current_attention_mask["value"]
                    if mask is None:
                        raise RuntimeError("Block component hook fired without an active attention mask")
                    tensor = _first_tensor(output)
                    if tensor is None:
                        raise RuntimeError(
                            f"Block {block_index} {component} output did not contain a tensor"
                        )
                    if tensor.ndim != 3:
                        raise RuntimeError(
                            f"Expected block {block_index} {component} output to have "
                            f"shape [batch, sequence, hidden], got {tuple(tensor.shape)}"
                        )
                    pooled = pool_hidden_state(
                        tensor,
                        mask,
                        self.config.extraction_mode,
                    ).float().detach().cpu().numpy()
                    component_chunks[(component, block_index)].append(pooled)

                return hook

            for module in component_modules:
                hook_handles.append(
                    module.module.register_forward_hook(
                        build_hook(module.component, module.block_index)
                    )
                )

        try:
            for start in range(0, len(prompts), self.config.batch_size):
                batch_prompts = prompts[start : start + self.config.batch_size]
                batch = self.tokenizer(
                    batch_prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                )
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                current_attention_mask["value"] = attention_mask
                out = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                    use_cache=False,
                )
                current_attention_mask["value"] = None
                hidden_states = out.hidden_states
                if hidden_states is None:
                    raise RuntimeError("Model did not return hidden states")

                token_counts = attention_mask.sum(dim=1)
                if layer_chunks is None:
                    layer_chunks = [[] for _ in range(len(hidden_states))]

                for layer_idx, hidden_state in enumerate(hidden_states):
                    prompt_vectors = pool_hidden_state(
                        hidden_state,
                        attention_mask,
                        self.config.extraction_mode,
                    ).float().cpu().numpy()
                    layer_chunks[layer_idx].append(prompt_vectors)

                all_lengths.append(token_counts.cpu().numpy().astype(np.int32))
        finally:
            current_attention_mask["value"] = None
            for handle in hook_handles:
                handle.remove()

        assert layer_chunks is not None
        layer_states = [
            np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
            for chunks in layer_chunks
        ]
        layer_infos = [
            LayerInfo(
                layer_index=idx,
                layer_type="embedding" if idx == 0 else "transformer",
                source_hidden_state_index=idx,
            )
            for idx in range(len(layer_states))
        ]
        if self.config.capture_block_components:
            seen_components = {
                module.component
                for module in component_modules
                if component_chunks.get((module.component, module.block_index))
            }
            if seen_components != {"attention", "mlp"}:
                raise RuntimeError(
                    "Block component capture did not collect both attention and MLP outputs; "
                    f"captured {sorted(seen_components)}"
                )
            for component in ("attention", "mlp"):
                for module in component_modules:
                    if module.component != component:
                        continue
                    chunks = component_chunks[(component, module.block_index)]
                    if not chunks:
                        continue
                    layer_states.append(
                        np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
                    )
                    layer_infos.append(
                        LayerInfo(
                            layer_index=module.block_index,
                            layer_type=component,
                            source_hidden_state_index=module.block_index,
                        )
                    )
        encoded = EncodedPromptSet(
            records=normalized_records,
            lengths=np.concatenate(all_lengths, axis=0).astype(np.int32, copy=False),
            layer_states=layer_states,
            layer_infos=layer_infos,
            extraction_mode=self.config.extraction_mode,
            extraction_description=EXTRACTION_MODE_DESCRIPTIONS[self.config.extraction_mode],
        )
        return filter_encoded_prompt_set(
            encoded,
            exact_length=self.config.exact_length,
            include_embedding=self.config.include_embedding,
            include_final_transformer_output=self.config.include_final_transformer_output,
        )
