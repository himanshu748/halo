"""Zero-copy Arrow text encoding through gigatoken for simple packed text bakes."""

from concurrent.futures import ThreadPoolExecutor

import awkward
import gigatoken
import numpy as np
import pyarrow as pa

_BUILD_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="gigatoken-load")
_BUILDERS = {}


def start_gigatoken_load(model_path: str) -> None:
    """Start building the model's gigatoken encoder while the input dataset is decoded."""
    key = str(model_path)
    if key not in _BUILDERS:
        _BUILDERS[key] = _BUILD_POOL.submit(gigatoken.Tokenizer, key)


def _shared_native(model_path: str):
    key = str(model_path)
    if key not in _BUILDERS:
        start_gigatoken_load(key)
    return _BUILDERS[key].result()


def _string_part(chunk: pa.Array) -> tuple[object, int] | None:
    if chunk.type != pa.string() or chunk.null_count:
        return None
    try:
        _, offsets_buffer, values_buffer = chunk.buffers()
        if offsets_buffer is None or values_buffer is None:
            return None
        width = np.int64 if pa.types.is_large_string(chunk.type) else np.int32
        offsets = np.frombuffer(offsets_buffer, dtype=width)[chunk.offset : chunk.offset + len(chunk) + 1]
        if len(chunk) == 0 or not bool((offsets[1:] > offsets[:-1]).all()):
            return None
        text = awkward.contents.ListOffsetArray(
            awkward.index.Index64(offsets.astype(np.int64)),
            awkward.contents.NumpyArray(
                np.frombuffer(values_buffer, dtype=np.uint8), parameters={"__array__": "char"}
            ),
            parameters={"__array__": "string"},
        )
        return text, len(chunk)
    except (TypeError, ValueError, OverflowError):
        return None


def encode_gigatoken_texts(model_path: str, column: pa.ChunkedArray, eos: int, workers: int) -> pa.Table | None:
    """Encode non-empty UTF-8 rows in order, appending EOS, without materializing Python strings.

    This intentionally covers the packed reference input shape only: non-null, non-empty rows and no truncation.
    Anything else returns ``None`` so the established encoder can handle it. A small number of Arrow chunks is
    encoded chunk by chunk, which lets the Parquet reader keep one contiguous large page suffix plus its small
    dictionary-encoded prefix without copying the whole text column.
    """
    if column.type != pa.string() or column.null_count or eos < 0 or column.num_chunks > 8:
        return None
    try:
        parts = []
        for chunk in column.chunks:
            part = _string_part(chunk)
            if part is None:
                return None
            parts.append(part)
        if not parts:
            return None
        rows_total = sum(rows for _, rows in parts)
        native = _shared_native(model_path)

        def encode_part(part):
            text, rows = part
            layout = awkward.to_layout(native.encode_batch(awkward.Array(text), parallel=True))
            ids_offsets = np.asarray(layout.offsets.data, dtype=np.int64)
            ids = np.asarray(layout.content.data)
            if len(ids_offsets) != rows + 1:
                raise ValueError("gigatoken row count changed")
            return ids_offsets, ids, rows

        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(parts)))) as pool:
            encoded = list(pool.map(encode_part, parts))

        tasks = []
        for ids_offsets, ids, rows in encoded:
            threads = max(1, min(workers, rows, int(np.ceil(workers * rows / rows_total))))
            bounds = np.linspace(0, rows, threads + 1).astype(np.int64)
            tasks.extend(
                (ids_offsets, ids, int(start), int(stop)) for start, stop in zip(bounds[:-1], bounds[1:], strict=True)
            )

        def encode_chunk(task):
            ids_offsets, ids, start, stop = task
            local = ids_offsets[start : stop + 1]
            offsets = local - local[0] + np.arange(stop - start + 1, dtype=np.int64)
            values = np.empty(int(offsets[-1]), dtype=np.int32)
            keep = np.ones(len(values), dtype=bool)
            keep[offsets[1:] - 1] = False
            values[keep] = ids[local[0] : local[-1]]
            values[offsets[1:] - 1] = eos
            return pa.array(offsets.astype(np.int32)), pa.py_buffer(values)

        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(tasks)))) as pool:
            blocks = list(pool.map(encode_chunk, tasks))
        count = max(values.size // 4 for _, values in blocks)
        ones = pa.Array.from_buffers(pa.int8(), count, [None, pa.py_buffer(b"\x01" * count)])
        ids_column = []
        masks = []
        for offsets, values in blocks:
            tokens = values.size // 4
            ids_column.append(
                pa.ListArray.from_arrays(offsets, pa.Array.from_buffers(pa.int32(), tokens, [None, values]))
            )
            masks.append(pa.ListArray.from_arrays(offsets, ones.slice(0, tokens)))
        return pa.table({"input_ids": pa.chunked_array(ids_column), "attention_mask": pa.chunked_array(masks)})
    except (OSError, TypeError, ValueError, OverflowError, pa.ArrowException):
        return None
