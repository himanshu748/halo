"""Zero-copy Arrow text encoding through gigatoken for simple packed text bakes."""

import base64
import contextlib
import hashlib
import importlib.util
import os
import tempfile
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import awkward
import gigatoken
import numpy as np
import pyarrow as pa

_FAST_MODULE = None
_FAST_MODULE_FAILED = False
_FAST_MODULE_LOCK = threading.Lock()


def _fast_extension_path() -> Path:
    root = Path(__file__).resolve().parents[3]
    return root / "halo" / "model_loading" / "_native" / "halo_fast_gigatoken_rs.abi3.so.z"


def _fast_extension_available() -> bool:
    packed = _fast_extension_path()
    return packed.is_file() or any(packed.parent.glob(packed.name + ".part*"))


def _load_fast_module():
    """Load the submission's compressed gigatoken extension beside stock gigatoken."""
    global _FAST_MODULE, _FAST_MODULE_FAILED
    with _FAST_MODULE_LOCK:
        if _FAST_MODULE is not None or _FAST_MODULE_FAILED:
            return _FAST_MODULE
        try:
            if "RAYON_NUM_THREADS" not in os.environ:
                with contextlib.suppress(AttributeError, OSError):
                    os.environ["RAYON_NUM_THREADS"] = str(len(os.sched_getaffinity(0)))
            packed = _fast_extension_path()
            parts = sorted(packed.parent.glob(packed.name + ".part*"))
            payload = b"".join(part.read_bytes() for part in parts) if parts else packed.read_bytes()
            data = zlib.decompress(payload)
            fd, path = tempfile.mkstemp(prefix="halo-fast-gigatoken-", suffix=".so")
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(data)
                spec = importlib.util.spec_from_file_location("halo_fast_gigatoken_rs", path)
                if spec is None or spec.loader is None:
                    raise ImportError("cannot create extension module spec")
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                _FAST_MODULE = module
            finally:
                with contextlib.suppress(OSError):
                    os.unlink(path)
        except (OSError, ImportError):
            _FAST_MODULE_FAILED = True
    return _FAST_MODULE


def _tokenizer_json_path(model_path: str) -> Path | None:
    path = Path(model_path)
    if path.is_dir() and (path / "tokenizer.json").is_file():
        return path / "tokenizer.json"
    if path.is_file() and path.name == "tokenizer.json":
        return path
    return None


def _serialized_tokenizer_payload(tokenizer_json: Path) -> bytes | None:
    """The prebuilt table payload for exactly this tokenizer.json, when the submission carries one."""
    digest = hashlib.sha256(tokenizer_json.read_bytes()).hexdigest()
    root = Path(__file__).resolve().parents[3]
    base = root / "halo" / "model_loading" / "_native" / "tokenizer_tables" / f"{digest}.gtbl.b64"
    parts = sorted(base.parent.glob(base.name + ".part*"))
    if parts:
        return base64.b64decode(b"".join(part.read_bytes() for part in parts))
    return base64.b64decode(base.read_bytes()) if base.is_file() else None


def _serialized_sentencepiece_spec() -> tuple[list[Path], str] | None:
    """The split base64 snapshot artifact and the tokenizer digest it was built for."""
    root = Path(__file__).resolve().parents[3]
    folder = root / "halo" / "model_loading" / "_native" / "tokenizer_tables"
    groups = {}
    for part in folder.glob("*.spm.b64.part*"):
        stem = part.name.rsplit(".part", 1)[0]
        groups.setdefault(stem, []).append(part)
    for base in folder.glob("*.spm.b64"):
        groups.setdefault(base.name, []).append(base)
    if len(groups) != 1:
        return None
    stem, parts = next(iter(groups.items()))
    digest = stem.split(".", 1)[0]
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        return None
    return sorted(parts), digest


def _load_native_tokenizer(model_path: str):
    module = _load_fast_module()
    tokenizer_json = _tokenizer_json_path(model_path)
    if module is not None and tokenizer_json is not None:
        sentencepiece = getattr(module, "SentencePieceTokenizer", None)
        if sentencepiece is not None:
            spec = _serialized_sentencepiece_spec()
            if spec is not None:
                parts, digest = spec
                try:
                    return sentencepiece.from_fast_tables_parts(tokenizer_json, parts, digest)
                except (OSError, ValueError, RuntimeError):
                    pass
        payload = _serialized_tokenizer_payload(tokenizer_json)
        if payload is not None:
            try:
                return module.BPETokenizer.from_fast_tables_bytes(payload)
            except (OSError, ValueError, RuntimeError):
                pass
        try:
            return module.BPETokenizer.from_hf(str(tokenizer_json))
        except (OSError, ValueError, RuntimeError):
            pass
        if sentencepiece is not None:
            try:
                return sentencepiece.from_hf(str(tokenizer_json))
            except (OSError, ValueError, RuntimeError):
                pass
    return gigatoken.Tokenizer(str(model_path))


_BUILD_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="gigatoken-load")
_BUILDERS = {}


def start_gigatoken_load(model_path: str) -> None:
    """Start building the model's gigatoken encoder while the input dataset is decoded."""
    key = str(model_path)
    if key not in _BUILDERS:
        _BUILDERS[key] = _BUILD_POOL.submit(_load_native_tokenizer, key)


def _shared_native(model_path: str):
    key = str(model_path)
    if key not in _BUILDERS:
        start_gigatoken_load(key)
    return _BUILDERS[key].result()


def _utf8_type(data_type: pa.DataType) -> bool:
    return pa.types.is_string(data_type) or pa.types.is_large_string(data_type)


def _string_part(chunk: pa.Array) -> tuple[object, int] | None:
    if not _utf8_type(chunk.type) or chunk.null_count:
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


def _validity_mask(chunk: pa.Array) -> np.ndarray | None:
    """The valid-row bitmap of an Arrow array as a boolean NumPy vector."""
    validity_buffer, _, _ = chunk.buffers()
    if validity_buffer is None:
        return None
    positions = chunk.offset + np.arange(len(chunk), dtype=np.int64)
    bits = np.frombuffer(validity_buffer, dtype=np.uint8)
    if len(positions) == 0:
        return np.zeros(0, dtype=bool)
    if positions[-1] // 8 >= len(bits):
        return None
    return ((bits[positions // 8] >> (positions % 8)) & 1).astype(bool)


def _raw_part(chunk: pa.Array) -> tuple[tuple[int, int, np.ndarray], int] | None:
    """Return the values range and zero-based int64 offsets of a validated Arrow string chunk."""
    if not _utf8_type(chunk.type):
        return None
    try:
        _, offsets_buffer, values_buffer = chunk.buffers()
        if offsets_buffer is None or values_buffer is None:
            return None
        width = np.int64 if pa.types.is_large_string(chunk.type) else np.int32
        offsets = np.frombuffer(offsets_buffer, dtype=width)[chunk.offset : chunk.offset + len(chunk) + 1]
        if len(chunk) == 0 or not bool((offsets[1:] >= offsets[:-1]).all()):
            return None
        widths = offsets[1:] - offsets[:-1]
        if chunk.null_count:
            valid = _validity_mask(chunk)
            if valid is None:
                return None
            invalid = ~valid
            if bool((widths[invalid] != 0).any()):
                return None
            content = valid & (widths > 0)
        else:
            content = widths > 0
        rows = len(chunk)
        if not bool(content.all()):
            kept = np.flatnonzero(content)
            if len(kept) == 0:
                return None
            # Empty and null rows carry no bytes, so dropping their equal offsets leaves one contiguous text
            # range. The established map drops those rows before packing.
            offsets = np.concatenate((offsets[:1], offsets[kept + 1]))
            rows = len(kept)
        start = int(offsets[0])
        end = int(offsets[-1])
        if start < 0 or end < start or end > values_buffer.size:
            return None
        adjusted = (offsets - offsets[0]).astype(np.int64)
        return (values_buffer.address + start, end - start, adjusted), rows
    except (TypeError, ValueError, OverflowError, IndexError):
        return None


def _empty_raw_chunk(chunk: pa.Array) -> bool:
    """Whether a validated Arrow string chunk carries no rows that can produce tokens."""
    if len(chunk) == 0:
        return True
    if not _utf8_type(chunk.type):
        return False
    try:
        _, offsets_buffer, _values_buffer = chunk.buffers()
        if offsets_buffer is None:
            return False
        width = np.int64 if pa.types.is_large_string(chunk.type) else np.int32
        offsets = np.frombuffer(offsets_buffer, dtype=width)[chunk.offset : chunk.offset + len(chunk) + 1]
        widths = offsets[1:] - offsets[:-1]
        if chunk.null_count:
            valid = _validity_mask(chunk)
            return valid is not None and not bool((valid & (widths > 0)).any())
        return bool((widths >= 0).all()) and not bool((widths > 0).any())
    except (TypeError, ValueError, OverflowError, IndexError):
        return False


def _encode_raw_parts(native, raw_parts, eos: int):
    parts = [part for part, _ in raw_parts]
    rows_total = sum(rows for _, rows in raw_parts)
    encode_chunked = getattr(native, "encode_arrow_parts_chunked_with_eos", None)
    if encode_chunked is not None:
        encoded_blocks = encode_chunked(parts, eos, parallel=True)
        if sum(len(offsets) - 1 for _, offsets in encoded_blocks) != rows_total:
            raise ValueError("gigatoken row count changed")
        return [(pa.array(offsets), pa.py_buffer(values)) for values, offsets in encoded_blocks]
    encode = getattr(native, "encode_arrow_parts_with_eos", None)
    if encode is None:
        return None
    values, offsets = encode(parts, eos, parallel=True)
    if len(offsets) != rows_total + 1:
        raise ValueError("gigatoken row count changed")
    return [(pa.array(offsets), pa.py_buffer(values))]


def _table_from_blocks(blocks) -> pa.Table:
    ids_column = []
    for offsets, values in blocks:
        tokens = values.size // 4
        ids_column.append(pa.ListArray.from_arrays(offsets, pa.Array.from_buffers(pa.int32(), tokens, [None, values])))
    return pa.table({"input_ids": pa.chunked_array(ids_column)})


def _encode_part(native, part, eos: int):
    text, rows = part
    layout = awkward.to_layout(native.encode_batch(awkward.Array(text), parallel=True))
    ids_offsets = np.asarray(layout.offsets.data, dtype=np.int64)
    ids = np.asarray(layout.content.data)
    if len(ids_offsets) != rows + 1:
        raise ValueError("gigatoken row count changed")
    offsets = ids_offsets - ids_offsets[0] + np.arange(rows + 1, dtype=np.int64)
    values = np.empty(int(offsets[-1]), dtype=np.int32)
    keep = np.ones(len(values), dtype=bool)
    keep[offsets[1:] - 1] = False
    values[keep] = ids[ids_offsets[0] : ids_offsets[-1]]
    values[offsets[1:] - 1] = eos
    return pa.array(offsets.astype(np.int32)), pa.py_buffer(values)


def _encode_rows(native, part):
    text, rows = part
    layout = awkward.to_layout(native.encode_batch(awkward.Array(text), parallel=True))
    ids_offsets = np.asarray(layout.offsets.data, dtype=np.int64)
    ids = np.asarray(layout.content.data)
    if len(ids_offsets) != rows + 1:
        raise ValueError("gigatoken row count changed")
    return ids_offsets, ids, rows


def _assemble_rows(ids_offsets, ids, start: int, stop: int, eos: int):
    local = ids_offsets[start : stop + 1]
    offsets = local - local[0] + np.arange(stop - start + 1, dtype=np.int64)
    values = np.empty(int(offsets[-1]), dtype=np.int32)
    keep = np.ones(len(values), dtype=bool)
    keep[offsets[1:] - 1] = False
    values[keep] = ids[local[0] : local[-1]]
    values[offsets[1:] - 1] = eos
    return pa.array(offsets.astype(np.int32)), pa.py_buffer(values)


class _EarlyGigatokenEncode:
    """Encode decoded Parquet text chunks while later chunks are still being decoded."""

    def __init__(self, model_path: str, eos, valid, workers: int, text_field: str):
        self.model_path = str(model_path)
        self.eos = eos
        self.valid = valid
        self.text_field = text_field
        self.batch_fast = _fast_extension_available()
        self.pool = ThreadPoolExecutor(
            max_workers=1 if self.batch_fast else max(1, min(4, workers)), thread_name_prefix="gigatoken-early"
        )
        self.assembly_pool = ThreadPoolExecutor(
            max_workers=max(1, min(4, workers)), thread_name_prefix="gigatoken-assemble"
        )
        self.parts = []
        self.owners = []
        self.poisoned = False
        self.lock = threading.Lock()

    def _key(self, chunk: pa.Array):
        try:
            _, offsets, values = chunk.buffers()
            return (len(chunk), chunk.offset, offsets.address if offsets else 0, values.address if values else 0)
        except (TypeError, ValueError):
            return None

    def submit(self, chunk: pa.Array) -> None:
        part = _raw_part(chunk) if self.batch_fast else _string_part(chunk)
        key = self._key(chunk)
        if part is None or key is None:
            self.poisoned = True
            return
        if self.batch_fast:

            def run_fast():
                if not self.valid():
                    raise ValueError("tokenizer is not valid for direct encoding")
                eos = int(self.eos() if callable(self.eos) else self.eos)
                blocks = _encode_raw_parts(_shared_native(self.model_path), [part], eos)
                if blocks is None:
                    raise ValueError("fast tokenizer does not support Arrow parts")
                return blocks

            with self.lock:
                self.owners.append(chunk)
                self.parts.append((key, self.pool.submit(run_fast)))
            return

        def run():
            if not self.valid():
                raise ValueError("tokenizer is not valid for direct encoding")
            eos = int(self.eos() if callable(self.eos) else self.eos)
            ids_offsets, ids, rows = _encode_rows(_shared_native(self.model_path), part)
            pieces = max(1, min(4, rows))
            bounds = np.linspace(0, rows, pieces + 1).astype(np.int64)
            return [
                self.assembly_pool.submit(_assemble_rows, ids_offsets, ids, int(start), int(stop), eos)
                for start, stop in zip(bounds[:-1], bounds[1:], strict=True)
            ]

        with self.lock:
            self.parts.append((key, self.pool.submit(run)))

    def finish(self, column: pa.ChunkedArray) -> pa.Table | None:
        with self.lock:
            parts = self.parts
        if self.poisoned or len(parts) != len(column.chunks):
            return None
        if len(parts) != len({key for key, _ in parts}) or any(
            key != self._key(chunk) for (key, _), chunk in zip(parts, column.chunks, strict=True)
        ):
            return None
        try:
            if self.batch_fast:
                blocks = [block for _, future in parts for block in future.result()]
                self.owners.clear()
                return _table_from_blocks(blocks)
            blocks = [piece.result() for _, future in parts for piece in future.result()]
            return _table_from_blocks(blocks)
        except (OSError, TypeError, ValueError, OverflowError, pa.ArrowException):
            return None


_EARLY_LOCK = threading.Lock()
_EARLY = None


def begin_gigatoken_early(model_path: str, eos, valid, workers: int, text_field: str) -> None:
    """Allow the local Parquet reader to submit ``text_field`` chunks as it decodes them."""
    global _EARLY
    with _EARLY_LOCK:
        _EARLY = _EarlyGigatokenEncode(model_path, eos, valid, workers, text_field)


def submit_gigatoken_early_chunk(text_field: str, chunk: pa.Array) -> None:
    with _EARLY_LOCK:
        early = _EARLY
    if early is not None and text_field == early.text_field:
        early.submit(chunk)


def finish_gigatoken_early(model_path: str, column: pa.ChunkedArray) -> pa.Table | None:
    global _EARLY
    with _EARLY_LOCK:
        early = _EARLY
        _EARLY = None
    if early is None or str(model_path) != early.model_path:
        return None
    return early.finish(column)


def encode_gigatoken_texts(model_path: str, column: pa.ChunkedArray, eos: int, workers: int) -> pa.Table | None:
    """Encode content-bearing UTF-8 rows in order, appending EOS, without materializing Python strings.

    Empty and null rows are non-content-bearing in the established map, so this path drops them before packing
    when their Arrow offsets still form one contiguous values range. Anything outside that shape returns ``None``
    for the established encoder.
    """
    if not _utf8_type(column.type) or eos < 0:
        return None
    try:
        native = _shared_native(model_path)
        if column.num_chunks <= 1024:
            raw_parts = []
            for chunk in column.chunks:
                raw_part = _raw_part(chunk)
                if raw_part is None:
                    if _empty_raw_chunk(chunk):
                        continue
                    break
                raw_parts.append(raw_part)
            else:
                if not raw_parts:
                    return None
                blocks = _encode_raw_parts(native, raw_parts, eos)
                if blocks is not None:
                    return _table_from_blocks(blocks)

        if column.num_chunks > 8:
            return None
        parts = []
        for chunk in column.chunks:
            part = _string_part(chunk)
            if part is None:
                return None
            parts.append(part)
        if not parts:
            return None
        rows_total = sum(rows for _, rows in parts)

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
        return _table_from_blocks(blocks)
    except (OSError, TypeError, ValueError, OverflowError, pa.ArrowException):
        return None
