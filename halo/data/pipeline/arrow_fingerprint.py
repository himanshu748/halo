"""Content fingerprints for ephemeral Arrow datasets."""

import struct

import pyarrow as pa
from datasets import DatasetInfo
from datasets.fingerprint import Hasher


def _append_array_buffers(array: pa.Array, parts: list[bytes | memoryview]) -> bool:
    dtype = array.type
    nested = pa.types.is_list(dtype) or pa.types.is_large_list(dtype) or pa.types.is_fixed_size_list(dtype)
    if not nested and not (
        pa.types.is_primitive(dtype)
        or pa.types.is_string(dtype)
        or pa.types.is_large_string(dtype)
        or pa.types.is_binary(dtype)
        or pa.types.is_large_binary(dtype)
    ):
        return False
    parts.append(struct.pack("<QQ", array.offset, len(array)))
    for buffer in array.buffers()[: dtype.num_buffers]:
        parts.append(struct.pack("<q", -1 if buffer is None else buffer.size))
        if buffer is not None:
            parts.append(memoryview(buffer))
    return not nested or _append_array_buffers(array.values, parts)


def find_arrow_fingerprint(table: pa.Table, *, split: str | None, info: DatasetInfo | None = None) -> str | None:
    """Hash schema, layout and buffers without serializing the table; return None for unsupported types."""
    parts: list[bytes | memoryview] = [b"halo-arrow-v1", Hasher.hash((split, info)).encode()]
    schema = table.schema.serialize()
    parts.extend((struct.pack("<QQ", schema.size, table.num_rows), memoryview(schema)))
    for column in table.columns:
        parts.append(struct.pack("<Q", column.num_chunks))
        for chunk in column.chunks:
            if not _append_array_buffers(chunk, parts):
                return None
    return Hasher.hash_bytes(parts)
