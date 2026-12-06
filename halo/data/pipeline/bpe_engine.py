"""Compile and call the ByteLevel BPE encoder on Arrow buffers."""

import ctypes as C
import hashlib
import logging
import os
import subprocess
import tempfile
import weakref
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import pyarrow as pa
import tokenizers

logger = logging.getLogger(__name__)

# The scanner's Unicode tables come from this release's bundled regex engine.
_TOKENIZERS_VERSION = "0.23.1"


class _Input(C.Structure):
    _fields_ = [
        ("offsets", C.c_void_p),
        ("data", C.c_void_p),
        ("validity", C.c_void_p),
        ("offset", C.c_int64),
        ("rows", C.c_int64),
        ("large", C.c_int32),
    ]


class _Block(C.Structure):
    _fields_ = [
        ("ids", C.c_void_p),
        ("offsets", C.c_void_p),
        ("mask", C.c_void_p),
        ("count", C.c_size_t),
        ("capacity", C.c_size_t),
        ("rows", C.c_uint32),
        ("ok", C.c_bool),
    ]


class _Output(C.Structure):
    _fields_ = [("blocks", C.POINTER(_Block)), ("count", C.c_size_t)]


@lru_cache(maxsize=1)
def _load_library(scratch: str) -> C.CDLL | None:
    source = Path(__file__).with_suffix(".c")
    started = perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix="halo-bpe-", dir=scratch) as directory:
            path = Path(directory) / "bpe.so"
            options = ["-std=c11", "-O3", "-fopenmp", "-shared", "-fPIC", "-o", path, source]
            kwargs = {"check": True, "capture_output": True, "text": True, "timeout": 30}
            try:
                subprocess.run(["gcc", "-march=native", *options], **kwargs)
            except subprocess.CalledProcessError:
                subprocess.run(["gcc", *options], **kwargs)
            lib = C.CDLL(os.fspath(path))
    except (OSError, subprocess.SubprocessError) as exc:
        logger.info("Native BPE unavailable: %s", getattr(exc, "stderr", None) or exc)
        return None
    logger.info("Native BPE compile and load: %.6f s", perf_counter() - started)
    signatures = (
        ("bpe_load_from_json", [C.c_char_p, C.c_size_t], C.c_void_p),
        ("bpe_free", [C.c_void_p], None),
        ("bpe_vocab_size", [C.c_void_p], C.c_uint32),
        ("bpe_length", [C.c_void_p], C.c_uint32),
        ("bpe_token_id", [C.c_void_p, C.c_char_p, C.c_size_t, C.c_bool], C.c_int32),
        (
            "bpe_encode_arrow_chunks",
            [C.c_void_p, C.POINTER(_Input), C.c_size_t, C.c_int32, C.c_int32, C.c_int32],
            C.POINTER(_Output),
        ),
        ("bpe_free_output", [C.POINTER(_Output)], None),
    )
    for name, args, result in signatures:
        function = getattr(lib, name)
        function.argtypes = args
        function.restype = result
    return lib


class _ArrowOwner:
    def __init__(self, lib: C.CDLL, out: C.POINTER(_Output)):
        self._release = weakref.finalize(self, lib.bpe_free_output, out)

    def array(self, dtype: pa.DataType, length: int, address: int | None) -> pa.Array:
        if not length:
            return pa.array([], type=dtype)
        buffer = pa.foreign_buffer(address, length * dtype.byte_width, base=self)
        return pa.Array.from_buffers(dtype, length, [None, buffer])


class ByteLevelBpe:
    """Own a validated native encoder and lend its output buffers to Arrow."""

    def __init__(self, lib: C.CDLL, handle: int, content: bytes):
        self._lib = lib
        self._handle = handle
        self._release = weakref.finalize(self, lib.bpe_free, handle)
        self.content_digest = hashlib.sha256(content).hexdigest()
        self.vocab_size = lib.bpe_vocab_size(handle)
        self.length = lib.bpe_length(handle)

    def token_id(self, token: str | None, *, added_only: bool = False) -> int | None:
        """Resolve a tokenizer JSON spelling to its ID."""
        if token is None:
            return None
        value = token.encode()
        result = self._lib.bpe_token_id(self._handle, value, len(value), added_only)
        return result if result >= 0 else None

    def encode(self, column: pa.ChunkedArray, *, threads: int, cap: int | None, eos: int | None) -> pa.Table | None:
        """Encode UTF-8 chunks in row order; return None when the native path cannot preserve the contract."""
        if not (pa.types.is_string(column.type) or pa.types.is_large_string(column.type)):
            return None
        if cap is not None and not 0 <= cap <= 2**31 - 1:
            return None
        chunks = [chunk for chunk in column.chunks if len(chunk)]
        inputs = (_Input * len(chunks))()
        for i, chunk in enumerate(chunks):
            validity, offsets, data = chunk.buffers()
            inputs[i] = _Input(
                offsets.address,
                data.address if data is not None else None,
                validity.address if validity is not None else None,
                chunk.offset,
                len(chunk),
                pa.types.is_large_string(column.type),
            )
        out = self._lib.bpe_encode_arrow_chunks(
            self._handle, inputs, len(chunks), threads, -1 if cap is None else cap, -1 if eos is None else eos
        )
        if not out:
            return None
        owner = _ArrowOwner(self._lib, out)
        ids, masks = [], []
        for i in range(out.contents.count):
            block = out.contents.blocks[i]
            if block.rows:
                offsets = owner.array(pa.int32(), block.rows + 1, block.offsets)
                ids.append(pa.ListArray.from_arrays(offsets, owner.array(pa.int32(), block.count, block.ids)))
                masks.append(pa.ListArray.from_arrays(offsets, owner.array(pa.int8(), block.count, block.mask)))
        return pa.table(
            {
                "input_ids": pa.chunked_array(ids, type=pa.list_(pa.int32())),
                "attention_mask": pa.chunked_array(masks, type=pa.list_(pa.int8())),
            }
        )


def load_byte_level_bpe(path: Path) -> ByteLevelBpe | None:
    """Load local ByteLevel BPE JSON if the native engine supports every relevant setting."""
    if tokenizers.__version__ != _TOKENIZERS_VERSION or not path.is_file():
        return None
    lib = _load_library(os.environ.get("TMPDIR") or tempfile.gettempdir())
    if lib is None:
        return None
    try:
        content = path.read_bytes()
    except OSError:
        return None
    handle = lib.bpe_load_from_json(content, len(content))
    return ByteLevelBpe(lib, handle, content) if handle else None
