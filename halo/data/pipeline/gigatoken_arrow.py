"""Zero-copy Arrow text encoding through gigatoken for simple packed text bakes."""

from concurrent.futures import ThreadPoolExecutor

import awkward
import gigatoken
import numpy as np
import pyarrow as pa


def encode_gigatoken_texts(model_path: str, column: pa.ChunkedArray, eos: int, workers: int) -> pa.Table | None:
    """Encode non-empty UTF-8 rows in order, appending EOS, without materializing Python strings.

    This intentionally covers the packed reference input shape only: non-null, non-empty rows and no truncation.
    Anything else returns ``None`` so the established encoder can handle it.
    """
    if column.type != pa.string() or column.null_count or eos < 0:
        return None
    try:
        strings = column.combine_chunks() if column.num_chunks != 1 else column.chunk(0)
        width = np.int64 if pa.types.is_large_string(strings.type) else np.int32
        text_offsets = np.frombuffer(strings.buffers()[1], dtype=width)[
            strings.offset : strings.offset + len(strings) + 1
        ]
        if len(strings) == 0 or not bool((text_offsets[1:] > text_offsets[:-1]).all()):
            return None
        text = awkward.contents.ListOffsetArray(
            awkward.index.Index64(text_offsets.astype(np.int64)),
            awkward.contents.NumpyArray(
                np.frombuffer(strings.buffers()[2], dtype=np.uint8), parameters={"__array__": "char"}
            ),
            parameters={"__array__": "string"},
        )
        native = gigatoken.Tokenizer(model_path)
        layout = awkward.to_layout(native.encode_batch(awkward.Array(text), parallel=True))
        ids_offsets = np.asarray(layout.offsets.data, dtype=np.int64)
        ids = np.asarray(layout.content.data)
        if len(ids_offsets) != len(strings) + 1:
            return None
        threads = max(1, min(workers, len(strings)))
        bounds = np.linspace(0, len(strings), threads + 1).astype(np.int64)

        def encode_chunk(start: int, stop: int):
            local = ids_offsets[start : stop + 1]
            offsets = local - local[0] + np.arange(stop - start + 1, dtype=np.int64)
            values = np.full(int(offsets[-1]), eos, dtype=np.int32)
            keep = np.ones(len(values), dtype=bool)
            keep[offsets[1:] - 1] = False
            values[keep] = ids[local[0] : local[-1]]
            return pa.array(offsets.astype(np.int32)), pa.py_buffer(values)

        with ThreadPoolExecutor(max_workers=threads) as pool:
            blocks = list(pool.map(encode_chunk, bounds[:-1], bounds[1:]))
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
