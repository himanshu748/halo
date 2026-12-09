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

# The optimization pays for itself on large text columns; small dimension/id columns stay on PyArrow's reader.
_MIN_FAST_COLUMN_BYTES = 8 << 20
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
    compiler = shutil.which("gcc") or shutil.which("cc")
    if compiler is None:
        return None
    source_key = hashlib.sha256(_NATIVE_C_PATH.read_bytes()).hexdigest()[:24]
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
        return None
    try:
        codec = pa.Codec(codec_name)
    except (TypeError, ValueError, pa.ArrowInvalid):
        return None
    return {
        "index": column_index,
        "name": field.name,
        "pages": plain_pages,
        "prefix_rows": prefix_rows,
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


def _decode_fast_column(path: str, plan: dict, lib: ctypes.CDLL, workers: int) -> pa.ChunkedArray:
    pages = plan["pages"]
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
                return pa.py_buffer(compressed)
            return codec.decompress(compressed, decompressed_size=uncompressed_size)

        try:
            with ThreadPoolExecutor(max_workers=min(workers, len(payloads))) as executor:
                decompressed = list(executor.map(decompress, payloads))
        finally:
            for compressed, _ in payloads:
                compressed.release()
            view.release()
    finally:
        mm.close()
        os.close(fd)

    if any(not isinstance(buffer, pa.Buffer) or not buffer.is_cpu for buffer in decompressed):
        raise ValueError("PyArrow codec did not return CPU buffers")
    prefix = _read_prefix(path, plan["name"], plan["prefix_rows"])
    contiguous = _decode_native_pages_contiguous(plan, decompressed, lib, workers)
    if contiguous is not None:
        if prefix is None:
            return contiguous
        return pa.chunked_array([prefix, contiguous], type=pa.string())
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

        with ThreadPoolExecutor(max_workers=1) as executor:
            standard_future = executor.submit(read_standard_columns)
            lib = _load_native_lib()
            if lib is None:
                return None
            decoded = {index: _decode_fast_column(path, plan, lib, workers) for index, plan in sorted(planned.items())}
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
