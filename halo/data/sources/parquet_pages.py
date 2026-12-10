"""Parallel page decoding for simple local Parquet string columns."""

import atexit
import ctypes
import hashlib
import mmap
import os
import shutil
import struct
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from halo.data.pipeline.gigatoken_arrow import _load_fast_module, submit_gigatoken_early_chunk

# The optimization pays for itself once a string column is large enough that PyArrow reader startup dominates small pages.
_MIN_FAST_COLUMN_BYTES = 32 << 20
_NATIVE_C_PATH = Path(__file__).with_name("parquet_pages_native.c")
_native_build_dir: tempfile.TemporaryDirectory[str] | None = None
_native_compile_lock = threading.Lock()
_native_compile_thread: threading.Thread | None = None
_native_lib_result: list[ctypes.CDLL | None] = []


class _InputPage(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("len", ctypes.c_uint64), ("rows", ctypes.c_int64)]


class _PageView(ctypes.Structure):
    _fields_ = [
        ("validity", ctypes.c_void_p),
        ("offsets", ctypes.c_void_p),
        ("values", ctypes.c_void_p),
        ("rows", ctypes.c_int64),
        ("value_bytes", ctypes.c_int64),
        ("non_null", ctypes.c_int64),
        ("error", ctypes.c_int32),
    ]


class _NativeResultOwner:
    def __init__(self, lib: ctypes.CDLL, handle: int) -> None:
        self._lib = lib
        self._handle = handle

    def __del__(self) -> None:
        if self._handle:
            self._lib.ppq_free_result(self._handle)
            self._handle = None


def _uvarint(buf, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while pos < len(buf) and shift < 64:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7
    raise ValueError("invalid compact-protocol varint")


def _zigzag(value: int) -> int:
    return (value >> 1) ^ -(value & 1)


def _compact_value(buf, pos: int, value_type: int):
    if value_type in (1, 2):
        return value_type == 1, pos
    if value_type == 3:
        return struct.unpack_from("b", buf, pos)[0], pos + 1
    if value_type in (4, 5, 6):
        value, pos = _uvarint(buf, pos)
        return _zigzag(value), pos
    if value_type == 7:
        return struct.unpack_from("<d", buf, pos)[0], pos + 8
    if value_type == 8:
        size, pos = _uvarint(buf, pos)
        if size > len(buf) - pos:
            raise ValueError("truncated compact binary")
        return bytes(buf[pos : pos + size]), pos + size
    if value_type in (9, 10):
        header = buf[pos]
        pos += 1
        count = header >> 4
        element_type = header & 15
        if count == 15:
            count, pos = _uvarint(buf, pos)
        values = []
        for _ in range(count):
            value, pos = _compact_value(buf, pos, element_type)
            values.append(value)
        return values, pos
    if value_type == 11:
        count, pos = _uvarint(buf, pos)
        values = {}
        if count:
            header = buf[pos]
            pos += 1
            key_type = header >> 4
            value_type = header & 15
            for _ in range(count):
                key, pos = _compact_value(buf, pos, key_type)
                value, pos = _compact_value(buf, pos, value_type)
                values[key] = value
        return values, pos
    if value_type == 12:
        return _compact_struct(buf, pos)
    raise ValueError(f"unsupported compact type {value_type}")


def _compact_struct(buf, pos: int) -> tuple[dict[int, object], int]:
    result = {}
    last_field = 0
    while True:
        if pos >= len(buf):
            raise ValueError("truncated compact struct")
        header = buf[pos]
        pos += 1
        if header == 0:
            return result, pos
        delta = header >> 4
        value_type = header & 15
        if delta:
            field_id = last_field + delta
        else:
            encoded, pos = _uvarint(buf, pos)
            field_id = _zigzag(encoded)
        value, pos = _compact_value(buf, pos, value_type)
        result[field_id] = value
        last_field = field_id


def _scan_pages(mm: mmap.mmap, start: int, end: int) -> list[tuple[int, int, int, int, int, dict, dict, dict]] | None:
    """Scan version-1 page headers as ``(offset, type, header bytes, compressed, uncompressed, v1, dict, v2)``."""
    pages = []
    pos = start
    try:
        while pos < end:
            page_start = pos
            header, data_start = _compact_struct(mm, pos)
            compressed = header.get(3)
            uncompressed = header.get(2)
            page_type = header.get(1)
            if (
                not isinstance(compressed, int)
                or not isinstance(uncompressed, int)
                or not isinstance(page_type, int)
                or compressed < 0
                or uncompressed < 0
                or data_start + compressed > end
            ):
                return None
            pages.append(
                (
                    page_start,
                    page_type,
                    data_start - page_start,
                    compressed,
                    uncompressed,
                    header.get(5) if isinstance(header.get(5), dict) else {},
                    header.get(7) if isinstance(header.get(7), dict) else {},
                    header.get(8) if isinstance(header.get(8), dict) else {},
                )
            )
            pos = data_start + compressed
    except (IndexError, struct.error, ValueError):
        return None
    return pages if pos == end else None


def _compile_native_lib() -> ctypes.CDLL | None:
    global _native_build_dir
    if not _NATIVE_C_PATH.is_file():
        return None
    source_key = hashlib.sha256(_NATIVE_C_PATH.read_bytes()).hexdigest()[:24]
    prebuilt_path = _NATIVE_C_PATH.with_name(f"parquet_pages_native.{source_key}.so")
    so_path = prebuilt_path
    if not so_path.is_file():
        compiler = shutil.which("gcc") or shutil.which("cc")
        if compiler is None:
            return None
        cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "halo-parquet-pages"
        try:
            cache_root.mkdir(parents=True, exist_ok=True)
        except OSError:
            build_dir = tempfile.TemporaryDirectory(prefix="halo_parquet_pages_")
            _native_build_dir = build_dir
            atexit.register(build_dir.cleanup)
            cache_root = Path(build_dir.name)
        so_path = cache_root / f"{source_key}.so"
    if not so_path.is_file():
        partial = cache_root / f"{source_key}.{os.getpid()}.partial"
        proc = subprocess.run(
            [
                compiler,
                "-O1",
                "-std=c11",
                "-shared",
                "-fPIC",
                "-pthread",
                f"-I{_NATIVE_C_PATH.parent}",
                str(_NATIVE_C_PATH),
                "-o",
                str(partial),
            ],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            return None
        try:
            os.replace(partial, so_path)
        except OSError:
            partial.unlink(missing_ok=True)
    try:
        lib = ctypes.CDLL(str(so_path))
    except OSError:
        return None
    lib.ppq_decode_plain_pages.argtypes = [ctypes.POINTER(_InputPage), ctypes.c_int, ctypes.c_int]
    lib.ppq_decode_plain_pages.restype = ctypes.c_void_p
    lib.ppq_result_views.argtypes = [ctypes.c_void_p]
    lib.ppq_result_views.restype = ctypes.POINTER(_PageView)
    lib.ppq_free_result.argtypes = [ctypes.c_void_p]
    lib.ppq_free_result.restype = None
    lib.ppq_decode_plain_pages_contiguous.argtypes = [ctypes.POINTER(_InputPage), ctypes.c_int, ctypes.c_int]
    lib.ppq_decode_plain_pages_contiguous.restype = ctypes.c_void_p
    lib.ppq_contiguous_rows.argtypes = [ctypes.c_void_p]
    lib.ppq_contiguous_rows.restype = ctypes.c_int64
    lib.ppq_contiguous_values.argtypes = [ctypes.c_void_p]
    lib.ppq_contiguous_values.restype = ctypes.c_int64
    lib.ppq_contiguous_offsets.argtypes = [ctypes.c_void_p]
    lib.ppq_contiguous_offsets.restype = ctypes.c_void_p
    lib.ppq_contiguous_values_ptr.argtypes = [ctypes.c_void_p]
    lib.ppq_contiguous_values_ptr.restype = ctypes.c_void_p
    lib.ppq_free_contiguous.argtypes = [ctypes.c_void_p]
    lib.ppq_free_contiguous.restype = None
    return lib


def _warm_native_lib() -> None:
    global _native_compile_thread
    with _native_compile_lock:
        if _native_compile_thread is None and not _native_lib_result:

            def compile_in_background() -> None:
                _native_lib_result.append(_compile_native_lib())

            _native_compile_thread = threading.Thread(target=compile_in_background, daemon=True)
            _native_compile_thread.start()


def _load_native_lib() -> ctypes.CDLL | None:
    _warm_native_lib()
    thread = _native_compile_thread
    if thread is not None:
        thread.join()
    return _native_lib_result[0] if _native_lib_result else None


def _page_rows(page) -> int:
    return int((page[5] or {}).get(1) or 0)


def _page_encoding(page) -> int | None:
    encoding = (page[5] or {}).get(2)
    return encoding if isinstance(encoding, int) else None


def _analyse_column(mm: mmap.mmap, parquet: pq.ParquetFile, column_index: int) -> dict | None:
    """A large optional UTF-8 column whose dictionary prefix PyArrow can read and whose suffix is PLAIN pages."""
    column = parquet.metadata.row_group(0).column(column_index)
    field = parquet.schema_arrow.field(column_index)
    if (
        column.physical_type != "BYTE_ARRAY"
        or not pa.types.is_string(field.type)
        or not field.nullable
        or column.total_uncompressed_size < _MIN_FAST_COLUMN_BYTES
    ):
        return None
    start = column.dictionary_page_offset or column.data_page_offset
    if not start or column.total_compressed_size <= 0:
        return None
    end = start + column.total_compressed_size
    pages = _scan_pages(mm, start, end)
    if pages is None:
        return None
    data_pages = [page for page in pages if page[1] == 0]
    if not data_pages or any(page[7] for page in data_pages):
        return None
    if any((page[5] or {}).get(3) != 3 or (page[5] or {}).get(4) != 3 for page in data_pages):
        return None
    if sum(_page_rows(page) for page in data_pages) != column.num_values:
        return None

    index = 0
    prefix_rows = 0
    while index < len(data_pages) and _page_encoding(data_pages[index]) in (2, 8):
        prefix_rows += _page_rows(data_pages[index])
        index += 1
    plain_pages = data_pages[index:]
    if not plain_pages or any(_page_encoding(page) != 0 for page in plain_pages):
        return None
    if sum(page[4] for page in plain_pages) < _MIN_FAST_COLUMN_BYTES:
        return None

    codec_name = str(column.compression).lower()
    if codec_name == "uncompressed":
        codec = None
    else:
        try:
            codec = pa.Codec(codec_name)
        except (TypeError, ValueError, pa.ArrowInvalid):
            return None
    dictionary_pages = [page for page in pages if page[1] == 2]
    return {
        "index": column_index,
        "name": field.name,
        "pages": plain_pages,
        "prefix_rows": prefix_rows,
        "prefix_pages": data_pages[:index],
        "dictionary_page": dictionary_pages[0] if len(dictionary_pages) == 1 else None,
        "codec": codec,
    }


def _read_prefix(path: str, name: str, rows: int) -> pa.Array | None:
    if rows == 0:
        return None
    parquet = pq.ParquetFile(path)
    batch = next(parquet.iter_batches(batch_size=rows, columns=[name]), None)
    if batch is None or batch.num_rows != rows:
        raise ValueError(f"could not read {rows} dictionary-encoded rows of {name}")
    return batch.column(0)


def _decode_hybrid_ints(data: bytes, pos: int, bit_width: int, count: int) -> list[int] | None:
    """Decode the RLE/bit-packed hybrid integer representation used by Parquet levels and dictionary indices."""
    values = []
    mask = (1 << bit_width) - 1
    value_bytes = (bit_width + 7) // 8
    while len(values) < count and pos < len(data):
        try:
            header, pos = _uvarint(data, pos)
        except ValueError:
            return None
        if header & 1:
            run_values = (header >> 1) * 8
            byte_count = (run_values * bit_width + 7) // 8
            if pos + byte_count > len(data):
                return None
            packed = data[pos : pos + byte_count]
            pos += byte_count
            accumulator = 0
            bits = 0
            decoded = []
            for byte in packed:
                accumulator |= byte << bits
                bits += 8
                while bits >= bit_width and len(decoded) < run_values:
                    decoded.append(accumulator & mask)
                    accumulator >>= bit_width
                    bits -= bit_width
            values.extend(decoded)
        else:
            run_values = header >> 1
            if pos + value_bytes > len(data):
                return None
            value = int.from_bytes(data[pos : pos + value_bytes], "little")
            pos += value_bytes
            values.extend([value] * run_values)
    return values[:count] if len(values) >= count else None


def _plain_strings_array(data: bytes, rows: int, order: list[int] | None = None) -> pa.StringArray | None:
    """Build a string array from concatenated PLAIN length-prefixed byte strings, preserving dictionary order."""
    try:
        spans = []
        pos = 0
        for _ in range(rows):
            if pos + 4 > len(data):
                return None
            width = struct.unpack_from("<i", data, pos)[0]
            pos += 4
            if width < 0 or pos + width > len(data):
                return None
            spans.append((pos, width))
            pos += width
        if pos != len(data) or any(width == 0 for _, width in spans):
            return None
        output_order = order if order is not None else list(range(rows))
        if len(output_order) != rows or any(index < 0 or index >= rows for index in output_order):
            return None
        total = sum(spans[index][1] for index in output_order)
        if total > np.iinfo(np.int32).max:
            return None
        offsets = np.empty(rows + 1, dtype=np.int32)
        values = ctypes.create_string_buffer(total)
        source = memoryview(data)
        destination = memoryview(values).cast("B")
        value_pos = 0
        for row, index in enumerate(output_order):
            start, width = spans[index]
            offsets[row] = value_pos
            destination[value_pos : value_pos + width] = source[start : start + width]
            value_pos += width
        destination.release()
        source.release()
        offsets[rows] = total
        offset_buffer = pa.foreign_buffer(offsets.ctypes.data, offsets.nbytes, base=offsets)
        value_buffer = pa.foreign_buffer(ctypes.addressof(values), total, base=values)
        return pa.Array.from_buffers(pa.string(), rows, [None, offset_buffer, value_buffer], null_count=0)
    except (TypeError, ValueError, OverflowError, AttributeError):
        return None


def _decode_dictionary_prefix(path: str, plan: dict) -> pa.StringArray | None:
    """Decode the common identity-index dictionary prefix without PyArrow's row-group reader."""
    rows = plan["prefix_rows"]
    dictionary_page = plan.get("dictionary_page")
    prefix_pages = plan.get("prefix_pages") or []
    if not rows or dictionary_page is None or sum(_page_rows(page) for page in prefix_pages) != rows:
        return None
    dictionary_header = dictionary_page[6]
    if dictionary_header.get(1) != rows or dictionary_header.get(2) != 0:
        return None
    fd = os.open(path, os.O_RDONLY)
    try:
        with mmap.mmap(fd, 0, access=mmap.ACCESS_READ) as mm:

            def payload(page):
                compressed = mm[page[0] + page[2] : page[0] + page[2] + page[3]]
                if plan["codec"] is None:
                    return bytes(compressed)
                return bytes(plan["codec"].decompress(compressed, decompressed_size=page[4]))

            dictionary_data = payload(dictionary_page)
            if len(dictionary_data) != dictionary_page[4]:
                return None
            dictionary = _plain_strings_array(dictionary_data, rows)
            if dictionary is None:
                return None
            indices = []
            for page in prefix_pages:
                data = payload(page)
                if len(data) != page[4] or len(data) < 5:
                    return None
                level_len = struct.unpack_from("<I", data, 0)[0]
                if level_len < 0 or 4 + level_len >= len(data):
                    return None
                count = _page_rows(page)
                levels = _decode_hybrid_ints(data[4 : 4 + level_len], 0, 1, count)
                if levels is None or any(level != 1 for level in levels):
                    return None
                pos = 4 + level_len
                bit_width = data[pos]
                if bit_width < 1 or bit_width > 32:
                    return None
                page_indices = _decode_hybrid_ints(data, pos + 1, bit_width, count)
                if page_indices is None:
                    return None
                indices.extend(page_indices)
            if len(indices) != rows:
                return None
            if indices == list(range(rows)):
                return dictionary
            return _plain_strings_array(dictionary_data, rows, indices)
    except (OSError, TypeError, ValueError, pa.ArrowException):
        return None


class _NativeContiguousOwner:
    def __init__(self, lib: ctypes.CDLL, handle: int) -> None:
        self._lib = lib
        self._handle = handle

    def __del__(self) -> None:
        if self._handle:
            self._lib.ppq_free_contiguous(self._handle)
            self._handle = None


def _decode_native_pages_contiguous(
    plan: dict, payload_buffers: list[pa.Buffer], lib: ctypes.CDLL, workers: int
) -> pa.StringArray | None:
    inputs = (_InputPage * len(payload_buffers))()
    rows = [_page_rows(page) for page in plan["pages"]]
    for index, (buffer, row_count) in enumerate(zip(payload_buffers, rows, strict=True)):
        inputs[index] = _InputPage(buffer.address, buffer.size, row_count)
    handle = lib.ppq_decode_plain_pages_contiguous(inputs, len(inputs), max(1, workers))
    if not handle:
        return None
    owner = _NativeContiguousOwner(lib, handle)
    rows = lib.ppq_contiguous_rows(handle)
    value_bytes = lib.ppq_contiguous_values(handle)
    offsets = pa.foreign_buffer(lib.ppq_contiguous_offsets(handle), (rows + 1) * 4, base=owner)
    values = pa.foreign_buffer(lib.ppq_contiguous_values_ptr(handle), value_bytes, base=owner)
    return pa.Array.from_buffers(pa.string(), rows, [None, offsets, values], null_count=0)


def _decode_native_pages(
    plan: dict, payload_buffers: list[pa.Buffer], lib: ctypes.CDLL, workers: int
) -> list[pa.Array]:
    inputs = (_InputPage * len(payload_buffers))()
    rows = [_page_rows(page) for page in plan["pages"]]
    for index, (buffer, row_count) in enumerate(zip(payload_buffers, rows, strict=True)):
        inputs[index] = _InputPage(buffer.address, buffer.size, row_count)
    handle = lib.ppq_decode_plain_pages(inputs, len(inputs), max(1, workers))
    if not handle:
        raise ValueError("native Parquet page decode failed")
    views = lib.ppq_result_views(handle)
    owner = _NativeResultOwner(lib, handle)
    chunks = []
    for index in range(len(payload_buffers)):
        view = views[index]
        if view.error:
            raise ValueError(f"native Parquet page decode error {view.error}")
        offsets = pa.foreign_buffer(view.offsets, (view.rows + 1) * 4, base=owner)
        values = pa.foreign_buffer(view.values, view.value_bytes, base=owner)
        validity = None
        if view.validity:
            validity = pa.foreign_buffer(view.validity, (view.rows + 7) // 8, base=owner)
        chunks.append(
            pa.Array.from_buffers(
                pa.string(),
                view.rows,
                [validity, offsets, values],
                null_count=view.rows - view.non_null,
            )
        )
    return chunks


def _decode_whole_column_native(path: str, plan: dict, workers: int) -> pa.ChunkedArray | None:
    """Decode one simple string column in a single pass through the fused extension.

    This covers the same narrow PLAIN/dictionary-prefix shape as the contiguous decoder, but decompresses each page
    directly into the column's final values layout instead of materializing every page first. It is a measured-use
    fast path only: unsupported layouts fall back to the established decoder.
    """
    module = _load_fast_module()
    decode = getattr(module, "_decode_string_pages", None) if module is not None else None
    codec = getattr(plan["codec"], "name", None) if plan["codec"] is not None else "uncompressed"
    codec_id = {"uncompressed": 0, "snappy": 1}.get(codec)
    if decode is None or codec_id is None:
        return None
    specs = []
    dictionary = plan.get("dictionary_page")
    if dictionary is not None:
        if dictionary[6].get(2) not in (0, 2):
            return None
        specs.append((0, dictionary[0] + dictionary[2], dictionary[3], dictionary[4], dictionary[6].get(1, -1)))
    for page in [*(plan.get("prefix_pages") or []), *plan["pages"]]:
        if _page_encoding(page) == 0:
            kind = 1
        elif _page_encoding(page) in (2, 8) and dictionary is not None:
            kind = 2
        else:
            return None
        specs.append((kind, page[0] + page[2], page[3], page[4], _page_rows(page)))
    if not specs:
        return None
    fd = os.open(path, os.O_RDONLY)
    if hasattr(mmap, "MAP_POPULATE"):
        try:
            mm = mmap.mmap(fd, 0, flags=mmap.MAP_SHARED | mmap.MAP_POPULATE, prot=mmap.PROT_READ)
        except (OSError, ValueError):
            mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
    else:
        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
    try:
        data = np.frombuffer(mm, dtype=np.uint8)
        page_specs = np.array(specs, dtype=np.int64).ravel()
        built = decode(data, page_specs, codec_id, True, workers)
        del data
    except (OSError, TypeError, ValueError, OverflowError):
        return None
    finally:
        os.close(fd)
        try:
            mm.close()
        except BufferError:
            return None
    if built is None:
        return None
    offsets, values = built
    rows = len(offsets) - 1
    if rows != plan["prefix_rows"] + sum(_page_rows(page) for page in plan["pages"]):
        return None
    array = pa.StringArray.from_buffers(rows, pa.py_buffer(offsets), pa.py_buffer(values))
    return pa.chunked_array([array], type=pa.string())


def _decode_fast_column(path: str, plan: dict, lib: ctypes.CDLL, workers: int) -> pa.ChunkedArray:
    pages = plan["pages"]

    def submit_early(chunk: pa.Array) -> None:
        submit_gigatoken_early_chunk(plan["name"], chunk)

    whole = _decode_whole_column_native(path, plan, workers)
    if whole is not None and whole.num_chunks == 1:
        submit_early(whole.chunk(0))
        return whole

    prefix = None
    if plan["prefix_rows"]:
        prefix = _decode_dictionary_prefix(path, plan)
        if prefix is None:
            prefix = _read_prefix(path, plan["name"], plan["prefix_rows"])
        if prefix is not None:
            submit_early(prefix)

    fd = os.open(path, os.O_RDONLY)
    mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
    try:
        view = memoryview(mm)
        payloads = []
        for page in pages:
            payload_start = page[0] + page[2]
            payloads.append((view[payload_start : payload_start + page[3]], page[4]))

        codec = plan["codec"]

        def decompress(payload: tuple[memoryview, int]) -> pa.Buffer:
            compressed, uncompressed_size = payload
            if codec is None:
                return pa.py_buffer(compressed.tobytes())
            return pa.Codec(codec.name).decompress(compressed, decompressed_size=uncompressed_size)

        group_count = min(8, len(plan["pages"]))
        group_rows = sum(_page_rows(page) for page in plan["pages"])
        target = max(1, (group_rows + group_count - 1) // group_count)
        groups = []
        page_index = 0
        while page_index < len(plan["pages"]):
            rows = 0
            stop = page_index
            while stop < len(plan["pages"]) and (rows < target or stop == page_index):
                rows += _page_rows(plan["pages"][stop])
                stop += 1
            groups.append((page_index, stop))
            page_index = stop

        contiguous = []
        decompressed = []
        contiguous_failed = False
        try:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                decompressing = iter(executor.map(decompress, payloads))
                for first, stop in groups:
                    group_buffers = [next(decompressing) for _ in range(first, stop)]
                    if any(not isinstance(buffer, pa.Buffer) or not buffer.is_cpu for buffer in group_buffers):
                        raise ValueError("PyArrow codec did not return CPU buffers")
                    decompressed.extend(group_buffers)
                    if contiguous_failed:
                        continue
                    group_plan = {**plan, "pages": plan["pages"][first:stop]}
                    group = _decode_native_pages_contiguous(group_plan, group_buffers, lib, workers)
                    if group is None:
                        contiguous = []
                        contiguous_failed = True
                        continue
                    submit_early(group)
                    contiguous.append(group)
        finally:
            for compressed, _ in payloads:
                compressed.release()
            view.release()
    finally:
        mm.close()
        os.close(fd)

    if contiguous:
        chunks = contiguous if prefix is None else [prefix, *contiguous]
        return chunks[0] if len(chunks) == 1 else pa.chunked_array(chunks, type=pa.string())
    chunks = _decode_native_pages(plan, decompressed, lib, workers)
    if prefix is not None:
        chunks.insert(0, prefix)
    return pa.chunked_array(chunks, type=pa.string())


def _combine_string_chunks_fast(column: pa.ChunkedArray, workers: int) -> pa.StringArray | None:
    """Concatenate non-null string chunks with parallel value copies, preserving row order."""
    if column.null_count:
        return None
    chunks = [chunk for chunk in column.chunks if len(chunk)]
    if not chunks:
        return pa.array([], type=pa.string())
    rows = sum(len(chunk) for chunk in chunks)
    offsets = np.empty(rows + 1, dtype=np.int32)
    spans = []
    row_base = 0
    value_base = 0
    try:
        for chunk in chunks:
            _, chunk_offsets, chunk_values = chunk.buffers()
            if chunk_offsets is None or chunk_values is None:
                return None
            raw = np.frombuffer(chunk_offsets, dtype=np.int32)
            part = raw[chunk.offset : chunk.offset + len(chunk) + 1]
            start, end = int(part[0]), int(part[-1])
            width = end - start
            spans.append((chunk, part, chunk_values, start, width, row_base, value_base))
            row_base += len(chunk)
            value_base += width
    except (TypeError, ValueError):
        return None
    total_values = value_base
    if total_values > np.iinfo(np.int32).max:
        return None
    values = ctypes.create_string_buffer(total_values)

    def copy_values(span):
        _, _, chunk_values, start, width, _, base = span
        ctypes.memmove(
            ctypes.c_void_p(ctypes.addressof(values) + base), ctypes.c_void_p(chunk_values.address + start), width
        )

    with ThreadPoolExecutor(max_workers=min(workers, len(spans))) as executor:
        list(executor.map(copy_values, spans))
    for _, part, _, start, _width, row_base, value_base in spans:
        offsets[row_base : row_base + len(part)] = part - start + value_base
    offsets[rows] = total_values
    offset_buffer = pa.foreign_buffer(offsets.ctypes.data, offsets.nbytes, base=offsets)
    value_buffer = pa.foreign_buffer(ctypes.addressof(values), total_values, base=values)
    return pa.Array.from_buffers(pa.string(), rows, [None, offset_buffer, value_buffer], null_count=0)


def read_simple_string_parquet(path: str, workers: int, single_chunk: bool = False) -> pa.Table | None:
    """Read a one-row-group local Parquet table, decoding large simple string columns page-parallel.

    The fast path is deliberately narrow: version-1 data pages, flat optional UTF-8 columns, dictionary-encoded
    rows only in a leading prefix, and PLAIN BYTE_ARRAY rows after it. Anything else returns ``None`` for the
    caller's ordinary PyArrow path.
    """
    try:
        parquet = pq.ParquetFile(path)
        if parquet.metadata.num_row_groups != 1:
            return None
        fd = os.open(path, os.O_RDONLY)
        try:
            with mmap.mmap(fd, 0, access=mmap.ACCESS_READ) as mm:
                plans = []
                for column_index in range(parquet.metadata.num_columns):
                    plan = _analyse_column(mm, parquet, column_index)
                    if plan is not None:
                        plans.append(plan)
        finally:
            os.close(fd)
        if not plans:
            return None

        _warm_native_lib()
        planned = {plan["index"]: plan for plan in plans}
        standard_indexes = [index for index in range(parquet.metadata.num_columns) if index not in planned]

        def read_standard_columns() -> dict[int, pa.ChunkedArray]:
            if not standard_indexes:
                return {}
            names = [parquet.schema_arrow.field(index).name for index in standard_indexes]
            table = pq.read_table(path, columns=names, use_threads=True, pre_buffer=False)
            return {index: table.column(name) for index, name in zip(standard_indexes, names, strict=True)}

        with ThreadPoolExecutor(max_workers=max(1, len(planned) + 1)) as executor:
            standard_future = executor.submit(read_standard_columns)
            lib = _load_native_lib()
            if lib is None:
                return None

            def plan_workers(plan: dict) -> int:
                # Small auxiliary string columns decode quickly even with few threads. Keeping them on a small
                # share lets them overlap the large text column instead of serializing ahead of it.
                total = sum(page[4] for page in plan["pages"])
                return max(1, min(2, workers)) if total < 32 << 20 else workers

            decode_futures = {
                index: executor.submit(_decode_fast_column, path, plan, lib, plan_workers(plan))
                for index, plan in sorted(planned.items())
            }
            decoded = {index: future.result() for index, future in decode_futures.items()}
            standard = standard_future.result()

        columns = []
        for index in range(parquet.metadata.num_columns):
            column = decoded.get(index, standard.get(index))
            if column is None:
                return None
            columns.append(column)
        if single_chunk:
            columns = [
                _combine_string_chunks_fast(column, workers) if isinstance(column, pa.ChunkedArray) else column
                for column in columns
            ]
            if any(column is None for column in columns):
                return None
        table = pa.Table.from_arrays(columns, schema=parquet.schema_arrow)
        return table if table.num_rows == parquet.metadata.num_rows else None
    except (OSError, TypeError, ValueError, pa.ArrowException):
        return None
