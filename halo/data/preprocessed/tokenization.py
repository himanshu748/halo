"""Offline tokenization of a corpus: text and VLM rows to input_ids, attention_mask and baked labels."""

import functools
import logging
from collections.abc import Callable
from contextlib import nullcontext
from typing import Any

import torch
from datasets import Dataset, DatasetInfo, Features, Value
from datasets.fingerprint import Hasher
from datasets.table import InMemoryTable
from jinja2 import TemplateError
from PIL import UnidentifiedImageError
from PIL.Image import DecompressionBombError
from transformers import AutoConfig, PreTrainedTokenizer

from halo.data.completion_spans import (
    PACKED_SPAN_POLICY,
    PADDED_SPAN_POLICY,
    SpanBounds,
    build_training_labels,
    mask_batch_to_completion_spans,
    resolve_span_bounds,
)
from halo.data.conversation import TEMPLATE_COLUMN_KNOBS, reject_unsupported_media_parts, resolve_json_value
from halo.data.pipeline.byte_bpe import (
    LocalByteBPETokenizer,
    compiled_byte_bpe,
    encode_byte_bpe,
    encode_threaded_byte_bpe,
)
from halo.data.pipeline.coordinated_map import coordinated_filter, coordinated_map, resolve_map_num_proc
from halo.data.pipeline.gigatoken_arrow import encode_gigatoken_texts, finish_gigatoken_early
from halo.data.pipeline.rejected_rows import is_valid_example, report_rejected_rows
from halo.data.pipeline.text_rows import (
    build_chat_row_processor,
    build_text_batch_processor,
    build_text_row_processor,
    text_render_kwargs,
)
from halo.data.pipeline.vlm_rows import build_vlm_history
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template
from halo.data.vlm_render import (
    VLM_GRID_COLUMNS,
    VLM_OUTPUT_FEATURES,
    render_vlm_training_text,
    resolve_image_token_ids,
    run_vlm_processor,
)
from halo.hardware import available_cpu_count, available_host_ram_bytes
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.model_preparation import find_generation_config
from halo.model_loading.tokenizer_backend import install_processor_backend, resolve_tokenizer_backend
from halo.model_loading.tokenizer_setup import (
    record_special_token_id,
    reject_unrendered_reasoning_effort,
    resolve_tokenizer,
)
from halo.runtime.ranks import is_multi_rank_run

logger = logging.getLogger(__name__)

# Per-row data failures, dropped with a warning. Image errors are named rather than ``OSError``, so a full disk aborts.
_VLM_ROW_DATA_ERRORS = (
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    FileNotFoundError,
    UnidentifiedImageError,
    DecompressionBombError,
    TemplateError,
)

# Rows the fully-masked-labels refusal probes at each end of a baked split.
_LABEL_PROBE_ROWS = 64
# What a batched raw-text map writes, pinned to the integer widths ``datasets`` itself gives these two columns, so a
# batch holding no kept row still types them and the map's Arrow is the row map's.
_TEXT_OUTPUT_FEATURES = Features({"input_ids": [Value("int32")], "attention_mask": [Value("int8")]})
# Byte BPE can emit at most one ID and mask per input byte, plus per-row EOS and offsets.
_TEXT_IN_MEMORY_BYTES = 3 * 1024**3
# The rows a batched raw-text map encodes at once.
_TEXT_MAP_BATCH_ROWS = 2048


def _completion_only_labels(
    input_ids: list[int],
    tokenizer: PreTrainedTokenizer,
    assistant_template: str,
    response_token_ids: list[int],
    eos_token_ids: frozenset[int],
    extra_ignore_token_ids: tuple[int, ...] = (),
    span_policy: dict[str, bool] = PADDED_SPAN_POLICY,
    span_bounds: SpanBounds | None = None,
) -> list[int]:
    """By the span rule every runtime collator labels through, so a baked row masks exactly like an untouched one;
    ``span_policy`` is that collator's, ``extra_ignore_token_ids`` (image tokens) are masked on top."""
    ids = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0)
    batch = {"input_ids": ids, "labels": ids.clone()}
    batch = mask_batch_to_completion_spans(
        batch,
        response_token_ids,
        eos_token_ids,
        train_on_last_assistant_only=False,
        response_prompt_template=assistant_template,
        tokenizer=tokenizer,
        span_policy=span_policy,
        extra_ignore_token_ids=extra_ignore_token_ids,
        span_bounds=span_bounds,
    )
    return batch["labels"][0].tolist()


def resolve_label_eos_token_ids(config: PreprocessingConfig, tokenizer: PreTrainedTokenizer) -> frozenset[int]:
    """The bake's turn terminators, which close a row's last assistant turn and end a completion span: what
    :func:`~halo.data.turn_markers.resolve_eos_token_ids` reads off the checkpoint's model and generation configs, as
    a run reads them off its model once it has recorded an ``eos_token`` override on both. An unreadable model config
    raises: GLM-4's turn terminators are listed only there."""
    hf_config = AutoConfig.from_pretrained(config.model_name_or_path, trust_remote_code=config.trust_remote_code)
    generation_config = find_generation_config(config.model_name_or_path)
    if config.eos_token:
        for level in (hf_config, generation_config):
            if level is not None:
                record_special_token_id(level, "eos_token_id", tokenizer.eos_token_id)
    return resolve_eos_token_ids(tokenizer, hf_config, generation_config)


def _report_dropped_rows(
    original_len: int,
    filtered_len: int,
    split_name: str,
    *,
    stage: str,
    cause: str,
    context: str,
    max_length: int,
) -> None:
    """Refuses a split that lost every row: a config error, and ``cause`` names the ones that apply to ``stage``."""
    if original_len > 0 and filtered_len == 0:
        raise ValueError(
            f"Every example in the '{split_name}' split was dropped during {stage} "
            f"({original_len} → 0). The usual cause is {cause}, not max_length={max_length}. "
            f"Inspect one raw example against the config."
        )

    report_rejected_rows(original_len, filtered_len, context)


def _drop_rejected_rows(
    tokenized: Dataset,
    config: PreprocessingConfig,
    split_name: str,
    *,
    stage: str,
    cause: str,
    context: str,
) -> Dataset:
    """Drops the rejection rows a row map wrote, then reports what it dropped."""
    original_len = len(tokenized)
    filtered = coordinated_filter(
        tokenized,
        is_valid_example,
        desc=f"filtering {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
    )
    _report_dropped_rows(
        original_len,
        len(filtered),
        split_name,
        stage=stage,
        cause=cause,
        context=context,
        max_length=config.max_length,
    )
    return filtered


def _arrow_text_input(dataset: Dataset, config: PreprocessingConfig) -> bool:
    return (
        dataset.format["type"] is None
        and dataset.features.get(config.text_field) == Value("string")
        and (config.pack_sequences or config.max_length > 0)
    )


def _direct_gigatoken_text_map(dataset, config, eos, workers, model_path):
    if is_multi_rank_run() or dataset._indices is not None or eos is None or not config.pack_sequences:
        return None
    column = dataset.data.column(config.text_field)
    available = available_host_ram_bytes()
    budget = min(_TEXT_IN_MEMORY_BYTES, available // 4) if available is not None else 0
    if 5 * column.nbytes + 9 * len(column) > budget:
        return None
    table = finish_gigatoken_early(str(model_path), column)
    if table is None:
        table = encode_gigatoken_texts(str(model_path), column, eos, min(workers, available_cpu_count()))
    if table is None:
        return None
    tokenized = Dataset(
        InMemoryTable(table),
        info=DatasetInfo(features=_TEXT_OUTPUT_FEATURES),
        fingerprint=Hasher.hash((dataset._fingerprint, "gigatoken", config.text_field, eos)),
    )
    tokenized._halo_all_rows_valid = True
    return tokenized


def _threaded_text_map(dataset, config, key, eos, backend, workers, model_path):
    if is_multi_rank_run() or dataset._indices is not None:
        return None
    column = dataset.data.column(config.text_field)
    available = available_host_ram_bytes()
    budget = min(_TEXT_IN_MEMORY_BYTES, available // 4) if available is not None else 0
    if 5 * column.nbytes + 9 * len(column) > budget:
        return None
    limit = -1 if config.pack_sequences else config.max_length - int(eos is not None)
    table = None
    direct_table = None
    if limit < 0 and eos is not None:
        direct_table = encode_gigatoken_texts(str(model_path), column, eos, min(workers, available_cpu_count()))
        table = direct_table
    if table is None:
        table = encode_threaded_byte_bpe(
            key, column, limit, -1 if eos is None else eos, backend, min(workers, available_cpu_count())
        )
    if table is None:
        return None
    tokenized = Dataset(
        InMemoryTable(table),
        info=DatasetInfo(features=_TEXT_OUTPUT_FEATURES),
        fingerprint=Hasher.hash((dataset._fingerprint, key, config.text_field, limit, eos)),
    )
    tokenized._halo_all_rows_valid = direct_table is not None
    return tokenized


def _map_text_rows(
    dataset: Dataset, tokenizer: PreTrainedTokenizer, config: PreprocessingConfig, split_name: str
) -> Dataset:
    """Raw-text rows through the batched processor, which leaves the rejected rows out itself."""
    process = build_text_batch_processor(
        tokenizer=tokenizer,
        max_length=config.max_length,
        append_eos=config.append_eos,
        truncate=not config.pack_sequences,
    )
    options = {
        "desc": f"tokenizing {split_name}",
        "num_proc": resolve_map_num_proc(config.num_proc),
        # Every source column goes, as at runtime: a source `labels` column would otherwise be baked as targets.
        "remove_columns": list(dataset.column_names),
        "batched": True,
        "batch_size": _TEXT_MAP_BATCH_ROWS,
        "features": _TEXT_OUTPUT_FEATURES,
    }
    backend = tokenizer.backend_tokenizer
    field = config.text_field
    eos = tokenizer.eos_token_id if config.append_eos else None
    limit = -1 if config.pack_sequences else config.max_length - int(eos is not None)
    arrow_strings = _arrow_text_input(dataset, config)
    with compiled_byte_bpe(backend) if arrow_strings else nullcontext() as key:
        if key is None:
            if arrow_strings:
                logger.info("Native byte BPE not enabled for this backend; using Hugging Face tokenization")
            tokenized = coordinated_map(dataset, process, input_columns=[field], **options)
        else:
            logger.info("Using native byte BPE for %s", split_name)
            tokenized = _threaded_text_map(
                dataset, config, key, eos, backend, options["num_proc"], tokenizer.name_or_path
            )

            def process_arrow(batch):
                column = batch[field]
                result = encode_byte_bpe(key, column, limit, -1 if eos is None else eos, tokenizer.backend_tokenizer)
                if result is None:
                    logger.warning("Native byte BPE could not encode an Arrow batch; using Hugging Face tokenization")
                    return process(column.to_pylist())
                return result

            if tokenized is None:
                tokenized = coordinated_map(dataset.with_format("arrow"), process_arrow, **options).with_format(None)
    skipped = getattr(tokenized, "_halo_all_rows_valid", False)
    if not skipped:
        _report_text_rejections(dataset, tokenized, config, split_name)
    return tokenized


def _report_text_rejections(dataset, tokenized, config, split_name):
    _report_dropped_rows(
        len(dataset),
        len(tokenized),
        split_name,
        stage="tokenization",
        cause=(
            "a wrong field name (check conversation_field / text_field) or an "
            "assistant_message_template that does not match the rendered assistant turn"
        ),
        context=f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
        max_length=config.max_length,
    )


def _reject_fully_masked_labels(tokenized: Dataset, split_name: str) -> None:
    """A mistyped assistant template masks everything without tripping the ``input_ids`` filters. Head and tail are
    probed, since an ordered dataset may open with legitimately masked rows."""
    total = len(tokenized)
    if total == 0 or "labels" not in tokenized.column_names:
        return
    indices = list(range(min(total, _LABEL_PROBE_ROWS)))
    if total > _LABEL_PROBE_ROWS:
        indices += list(range(max(total - _LABEL_PROBE_ROWS, _LABEL_PROBE_ROWS), total))
    probe = tokenized.select(indices)
    if all(all(v == LABEL_IGNORE_INDEX for v in row) for row in probe["labels"]):
        raise ValueError(
            f"Every probed label in '{split_name}' ({len(probe)} rows from head and tail) is "
            f"the ignore index ({LABEL_IGNORE_INDEX}): the assistant_message_template never "
            f"matched a rendered assistant turn, so this dataset would train ZERO tokens. "
            f"Check the template against the tokenizer's chat template before re-preprocessing."
        )


def _row_processor(
    config: PreprocessingConfig, tokenizer: PreTrainedTokenizer, eos_token_ids: frozenset[int] | None
) -> Callable:
    """A packed raw-text artifact leaves the overflow to the strategy."""
    if config.mode == "text":
        return build_text_row_processor(
            tokenizer=tokenizer,
            max_length=config.max_length,
            text_field=config.text_field,
            append_eos=config.append_eos,
            truncate=not config.pack_sequences,
        )
    return build_chat_row_processor(
        tokenizer=tokenizer,
        max_length=config.max_length,
        add_generation_prompt=False,
        eos_token_ids=eos_token_ids,
        **text_render_kwargs(config),
    )


def _bake_labels(
    tokenized: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str,
    eos_token_ids: frozenset[int] | None,
) -> Dataset:
    """Baked for good (the artifact's collators only pad): completion-only under the span policy of the collator that
    would have masked them, else none. Stored at ``input_ids``' integer width, which inference would widen."""
    if not config.train_on_completions_only:
        return tokenized
    marker = config.assistant_message_template
    response_token_ids = tokenize_response_template(marker, tokenizer)
    span_bounds = resolve_span_bounds(tokenizer, marker, eos_token_ids)
    span_policy = PACKED_SPAN_POLICY if config.pack_sequences else PADDED_SPAN_POLICY
    return coordinated_map(
        tokenized,
        lambda x: {
            "labels": _completion_only_labels(
                x["input_ids"],
                tokenizer,
                marker,
                response_token_ids,
                eos_token_ids=eos_token_ids,
                span_bounds=span_bounds,
                span_policy=span_policy,
            )
        },
        desc=f"masking completions in {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
        features=Features({**tokenized.features, "labels": tokenized.features["input_ids"]}),
        # Two artifacts of one corpus can differ by the span policy alone.
        cache_key_extras={
            "completion_only": True,
            "assistant_template": marker,
            "eos_token_ids": sorted(eos_token_ids),
            "span_policy": span_policy,
        },
    )


def tokenize_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer | LocalByteBPETokenizer,
    config: PreprocessingConfig,
    split_name: str = "train",
    *,
    eos_token_ids: frozenset[int] | None = None,
) -> Dataset:
    """Input_ids and attention_mask, plus labels under ``train_on_completions_only``; resolves unset terminators.
    Refuses ``reasoning_effort_field`` under a template that renders no level, as run setup does, since a run training
    the baked rows renders none of them."""
    reject_unrendered_reasoning_effort(tokenizer, config.reasoning_effort_field)
    if isinstance(tokenizer, LocalByteBPETokenizer):
        if (
            config.mode == "text"
            and config.tokenizer_backend == "hf"
            and not config.train_on_completions_only
            and _arrow_text_input(dataset, config)
            and tokenizer.halo_native_valid
            and not is_multi_rank_run()
            and dataset._indices is None
        ):
            eos = tokenizer.eos_token_id if config.append_eos else None
            tokenized = _direct_gigatoken_text_map(
                dataset, config, eos, resolve_map_num_proc(config.num_proc), tokenizer.name_or_path
            )
            if tokenized is not None:
                logger.info("Using gigatoken byte BPE for %s", split_name)
                return tokenized
            with compiled_byte_bpe(model=tokenizer.model) as key:
                if key is not None:
                    tokenized = _threaded_text_map(
                        dataset,
                        config,
                        key,
                        eos,
                        tokenizer,
                        resolve_map_num_proc(config.num_proc),
                        tokenizer.name_or_path,
                    )
                    if tokenized is not None:
                        logger.info("Using local native byte BPE for %s", split_name)
                        if not getattr(tokenized, "_halo_all_rows_valid", False):
                            _report_text_rejections(dataset, tokenized, config, split_name)
                        return tokenized
        tokenizer = tokenizer.hugging_face()
    tokenizer = resolve_tokenizer_backend(tokenizer, config.tokenizer_backend)
    if config.mode != "text" and eos_token_ids is None:
        eos_token_ids = resolve_label_eos_token_ids(config, tokenizer)

    logger.info(f"Tokenizing {split_name} split ({len(dataset)} examples)...")
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if (
        config.mode == "text"
        and config.tokenizer_backend == "hf"
        and backend is not None
        and backend.padding is None
        and backend.truncation is None
    ):
        # The batched map leaves the rejected rows out itself, so nothing filters them afterwards.
        tokenized = _map_text_rows(dataset, tokenizer, config, split_name)
    else:
        tokenized = coordinated_map(
            dataset,
            _row_processor(config, tokenizer, eos_token_ids),
            desc=f"tokenizing {split_name}",
            num_proc=resolve_map_num_proc(config.num_proc),
            # Every source column goes, as at runtime: a source `labels` column would otherwise be baked as targets.
            remove_columns=list(dataset.column_names),
        )
        tokenized = _drop_rejected_rows(
            tokenized,
            config,
            split_name,
            stage="tokenization",
            cause=(
                "a wrong field name (check conversation_field / text_field) or an "
                "assistant_message_template that does not match the rendered assistant turn"
            ),
            context=f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
        )
    tokenized = _bake_labels(tokenized, tokenizer, config, split_name, eos_token_ids)
    _reject_fully_masked_labels(tokenized, split_name)
    return tokenized


def _vision_columns(result: Any) -> dict[str, Any]:
    """Stored form: float16 ``pixel_values`` bytes with their shape, the patch grid as a list."""
    columns = {}
    if "pixel_values" in result:
        pixel_values = result["pixel_values"]
        if hasattr(pixel_values, "numpy"):
            pixel_values = pixel_values.numpy()
        columns["pixel_values"] = pixel_values.astype("float16").tobytes()
        columns["pixel_values_shape"] = list(pixel_values.shape)
    for column in VLM_GRID_COLUMNS:
        if column in result:
            grid = result[column]
            if hasattr(grid, "numpy"):
                grid = grid.numpy()
            columns[column] = grid.tolist() if hasattr(grid, "tolist") else grid
    return columns


def _vlm_labels(
    input_ids: list[int],
    attention_mask: list[int],
    *,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    response_token_ids: list[int] | None,
    image_token_ids: tuple[int, ...],
    eos_token_ids: frozenset[int],
    span_bounds: SpanBounds | None,
) -> list[int]:
    if config.train_on_completions_only:
        return _completion_only_labels(
            input_ids,
            tokenizer,
            config.assistant_message_template,
            response_token_ids,
            extra_ignore_token_ids=image_token_ids,
            eos_token_ids=eos_token_ids,
            span_bounds=span_bounds,
        )
    # The runtime builder, given the row's all-ones mask so its pad-value fallback cannot erase a real EOS at pad==eos.
    return build_training_labels(
        torch.tensor(input_ids, dtype=torch.long),
        tokenizer,
        None,
        False,
        extra_ignore_token_ids=image_token_ids,
        attention_mask=torch.tensor(attention_mask, dtype=torch.long),
    ).tolist()


def tokenize_vlm_row(
    example: dict[str, Any],
    *,
    config: PreprocessingConfig,
    processor: Any,
    tokenizer: PreTrainedTokenizer,
    response_token_ids: list[int] | None,
    image_token_ids: tuple[int, ...],
    eos_token_ids: frozenset[int],
    span_bounds: SpanBounds | None,
) -> dict[str, Any]:
    """Through the runtime VLM path's own builder and renderer, so it tokenizes as an untouched run renders it, its
    last assistant turn closed against ``eos_token_ids`` alike. An empty, over-length or bad-data row becomes the
    all-None row, Arrow-safe because the map pins ``VLM_OUTPUT_FEATURES``. A media part no collator feeds raises
    instead: dropping it would leave an artifact looking whole with those rows gone."""
    reject_unsupported_media_parts(example.get(config.conversation_field), "A row of this VLM bake")
    try:
        raw_conversation = resolve_json_value(example.get(config.conversation_field))
        if not raw_conversation:
            return dict.fromkeys(VLM_OUTPUT_FEATURES)
        history, images = build_vlm_history(
            raw_conversation,
            example.get(config.images_field) if config.images_field else None,
            system_prompt=config.system_prompt,
            model_supports_system_role=config.model_supports_system_role,
        )
        # No truncation: cutting expanded image placeholders desyncs text from vision.
        text = render_vlm_training_text(processor, tokenizer, history, eos_token_ids)
        result = run_vlm_processor(processor, [text], [images], padding=False, truncation=False)
        # Text-only rows may drop such extras, being derivable from input_ids alone.
        unsupported = set(result) - set(VLM_OUTPUT_FEATURES)
        if unsupported and images:
            raise NotImplementedError(
                f"Processor emitted vision keys {sorted(unsupported)} the preprocessed VLM schema "
                "cannot store — train this model family through the runtime VLM path instead."
            )
        input_ids, attention_mask = result["input_ids"], result["attention_mask"]
        input_ids = input_ids[0] if input_ids.dim() == 2 else input_ids
        attention_mask = attention_mask[0] if attention_mask.dim() == 2 else attention_mask
        if input_ids.shape[0] > config.max_length:
            return dict.fromkeys(VLM_OUTPUT_FEATURES)
        output = {
            **dict.fromkeys(VLM_OUTPUT_FEATURES),
            **_vision_columns(result),
            "input_ids": input_ids.tolist(),
            "attention_mask": attention_mask.tolist(),
        }
        output["labels"] = _vlm_labels(
            output["input_ids"],
            output["attention_mask"],
            tokenizer=tokenizer,
            config=config,
            response_token_ids=response_token_ids,
            image_token_ids=image_token_ids,
            eos_token_ids=eos_token_ids,
            span_bounds=span_bounds,
        )
        return output
    except _VLM_ROW_DATA_ERRORS as e:
        logger.warning(f"Dropping VLM example ({type(e).__name__}: {e})")
        return dict.fromkeys(VLM_OUTPUT_FEATURES)


def tokenize_vlm_dataset(
    dataset: Dataset,
    processor: Any,
    config: PreprocessingConfig,
    split_name: str = "train",
    *,
    eos_token_ids: frozenset[int] | None = None,
) -> Dataset:
    """Input_ids with expanded placeholders, attention_mask, labels, fp16 ``pixel_values`` and their patch grid;
    resolves unset terminators."""
    unrendered = [knob for knob in (*TEMPLATE_COLUMN_KNOBS, "interleaved_thinking") if getattr(config, knob)]
    if unrendered:
        raise NotImplementedError(
            f"VLM offline preprocessing does not render {unrendered} — the preprocessed tokenization would silently "
            f"diverge from the runtime render. Train these datasets through the runtime VLM path instead."
        )
    logger.info(f"Tokenizing VLM {split_name} split ({len(dataset)} examples)...")

    processor = install_processor_backend(processor, config.tokenizer_backend)
    tokenizer = resolve_tokenizer(processor)
    if eos_token_ids is None:
        eos_token_ids = resolve_label_eos_token_ids(config, tokenizer)
    tokenize_row = functools.partial(
        tokenize_vlm_row,
        config=config,
        processor=processor,
        tokenizer=tokenizer,
        response_token_ids=(
            tokenize_response_template(config.assistant_message_template, tokenizer)
            if config.train_on_completions_only
            else None
        ),
        # Read once from the full vocab; sorted so the key does not depend on set order.
        image_token_ids=tuple(sorted(resolve_image_token_ids(tokenizer, processor))),
        eos_token_ids=eos_token_ids,
        span_bounds=(
            resolve_span_bounds(tokenizer, config.assistant_message_template, eos_token_ids, template_owner=processor)
            if config.train_on_completions_only
            else None
        ),
    )
    tokenized = coordinated_map(
        dataset,
        tokenize_row,
        desc=f"tokenizing VLM {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
        remove_columns=[col for col in dataset.column_names if col not in VLM_OUTPUT_FEATURES],
        features=VLM_OUTPUT_FEATURES,
        # The key reads ``config`` by type alone, so every field the row reads rides here; the pixel budget lives on
        # the image processor.
        cache_key_extras={
            "max_length": config.max_length,
            "conversation_field": config.conversation_field,
            "system_prompt": config.system_prompt,
            "model_supports_system_role": config.model_supports_system_role,
            "images_field": config.images_field,
            "train_on_completions_only": config.train_on_completions_only,
            "assistant_template": config.assistant_message_template,
            "eos_token_ids": sorted(eos_token_ids),
            "min_pixels": config.min_pixels,
            "max_pixels": config.max_pixels,
        },
    )
    tokenized = _drop_rejected_rows(
        tokenized,
        config,
        split_name,
        stage="VLM tokenization",
        cause=(
            "a wrong field name (check conversation_field), a processor that cannot render the "
            "conversations, or an assistant_message_template that does not match the rendered "
            "assistant turn"
        ),
        context=f"VLM tokenization of '{split_name}'",
    )
    _reject_fully_masked_labels(tokenized, split_name)
    return tokenized
