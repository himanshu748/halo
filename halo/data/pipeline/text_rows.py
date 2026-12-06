"""Text row processors: the per-row chat render and tokenization a coordinated map runs over a text corpus."""

import functools
import os
from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from transformers import PreTrainedTokenizer

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.fast_bpe import build_fast_bpe
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy
from halo.models.introspection.context_window import is_bounded_length

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    return tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed."""
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    tokenize_row = functools.partial(tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs)

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if len(tokenized["input_ids"]) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def build_text_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Row map for raw-text (pretraining) documents: a trailing EOS per document so packing keeps boundaries, the typed
    rejection row for empty text. ``truncate=False`` when packing leaves the overflow to the strategy (``bfd_split``
    keeps it, ``bfd`` drops it)."""
    eos_id = tokenizer.eos_token_id

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        text = row.get(text_field)
        if not isinstance(text, str) or not text:
            return build_rejection_row()
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        add_eos = append_eos and eos_id is not None
        # Reserve the last slot for EOS before appending, so an at/over-max_length doc keeps its EOS.
        if truncate:
            cap = max_length - 1 if add_eos else max_length
            if len(ids) > cap:
                ids = ids[:cap]
        if add_eos:
            ids = ids + [eos_id]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    return process_row


def build_text_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
    num_threads: int = 1,
) -> Callable[[dict[str, list] | pa.Table], pa.Table]:
    """The batched form of :func:`build_text_row_processor`, writing the Arrow a text bake stores: one encode call per
    batch instead of one tokenizer call per row, the ids assembled into Arrow lists instead of Python lists, and a row
    the row map answers with the rejection row left out, so the map writes each kept row once instead of writing every
    row and filtering the rejected ones out of a second pass. Its ids are the row map's."""
    eos_id = tokenizer.eos_token_id
    add_eos = append_eos and eos_id is not None
    cap = max_length - 1 if add_eos else max_length
    use_gigatoken = type(tokenizer) is GigatokenTokenizerProxy
    parallel = False if num_threads == 1 else None
    fast_bpe = None if use_gigatoken else build_fast_bpe(tokenizer, num_threads)
    backend = tokenizer.backend_tokenizer
    if fast_bpe is None and num_threads > 1:
        # One map uses the cores that its per-row worker processes used before; Rayon inherits their CPU affinity.
        if not use_gigatoken:
            os.environ["TOKENIZERS_PARALLELISM"] = "true"
        os.environ.setdefault("RAYON_NUM_THREADS", str(num_threads))

    def encode_python_rows(batch: dict[str, list]) -> list:
        texts = [text for text in batch.get(text_field, ()) if isinstance(text, str) and text]
        if not texts:
            return []
        if use_gigatoken:
            return tokenizer.encode_batch(texts, parallel=parallel)
        if fast_bpe is not None:
            encoded = fast_bpe.encode_batch(texts)
            if fast_bpe.returns_buffers:
                return [np.frombuffer(ids, dtype=np.uint32) if not isinstance(ids, list) else ids for ids in encoded]
            return encoded
        return [encoding.ids for encoding in backend.encode_batch_fast(texts, add_special_tokens=False)]

    def process_batch(batch: dict[str, list] | pa.Table) -> pa.Table:
        if use_gigatoken and isinstance(batch, pa.Table):
            column = batch[text_field]
            keep = pc.not_equal(column, "")
            if column.null_count or not pc.all(keep).as_py():
                column = pc.filter(column, keep)
            strings = column.chunk(0) if column.num_chunks == 1 else column.combine_chunks()
            encoded = tokenizer.encode_arrow_batch(strings, parallel=parallel) if len(strings) else []
        else:
            encoded = encode_python_rows(batch)
        if not add_eos:
            encoded = [ids for ids in encoded if len(ids)]
        # Reserve the last slot for EOS before appending, so an at/over-max_length doc keeps its EOS.
        lengths = np.fromiter(
            (min(len(ids), cap) if truncate else len(ids) for ids in encoded),
            dtype=np.int64,
            count=len(encoded),
        )
        if add_eos:
            lengths += 1
        offsets = np.zeros(len(encoded) + 1, dtype=np.int64)
        np.cumsum(lengths, out=offsets[1:])
        values = np.empty(int(offsets[-1]), dtype=np.int32)
        at = 0
        for ids, length in zip(encoded, lengths, strict=True):
            kept = int(length) - 1 if add_eos else int(length)
            if kept < len(ids):
                ids = ids[:kept]
            values[at : at + kept] = ids
            if add_eos:
                values[at + kept] = eos_id
            at += int(length)
        # An over-long batch raises here rather than wrapping a 32-bit offset.
        arrow_offsets = pa.array(offsets, type=pa.int32())
        return pa.table(
            {
                "input_ids": pa.ListArray.from_arrays(arrow_offsets, pa.array(values)),
                "attention_mask": pa.ListArray.from_arrays(
                    arrow_offsets, pa.array(np.ones(len(values), dtype=np.int8))
                ),
            }
        )

    return process_batch
