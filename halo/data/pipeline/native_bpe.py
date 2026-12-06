"""Source-built batch encoder for literal-replacement BPE tokenizers."""

import ctypes as ct
import hashlib
import marshal
import shutil
import subprocess
import sys
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
from tokenizers import Tokenizer

from halo.data.pipeline.native_bpe_model import model_data, parse_model

_ADAPTER = Path(__file__)
_SOURCE = _ADAPTER.with_suffix(".cpp")
_TABLES_SOURCE = _ADAPTER.with_name("native_bpe_tables.c")
_PREPARER = _ADAPTER.with_name("native_bpe_model.py")
_pending_builds = weakref.WeakKeyDictionary()


class NativeBpeBuild:
    def __init__(self, compiler, optimization, tables_compiler):
        self.preparation = None
        self.tables_process = None
        self.directory = TemporaryDirectory(prefix="halo-bpe-")
        self.library = str(Path(self.directory.name) / "bpe.so")
        try:
            self.process = subprocess.Popen(
                [
                    compiler,
                    "-std=c++20",
                    optimization,
                    "-march=native",
                    "-pthread",
                    "-shared",
                    "-fPIC",
                    str(_SOURCE),
                    "-o",
                    self.library,
                ]
            )
        except BaseException:
            self.directory.cleanup()
            raise
        if tables_compiler:
            self.tables_library = str(Path(self.directory.name) / "tables.so")
            try:
                self.tables_process = subprocess.Popen(
                    [
                        tables_compiler,
                        "-std=c11",
                        "-O2",
                        "-pthread",
                        "-shared",
                        "-fPIC",
                        str(_TABLES_SOURCE),
                        "-o",
                        self.tables_library,
                    ]
                )
            except BaseException:
                self.close()
                raise

    def finish(self):
        if status := self.process.wait():
            raise subprocess.CalledProcessError(status, self.process.args)

    def finish_tables(self):
        if status := self.tables_process.wait():
            raise subprocess.CalledProcessError(status, self.tables_process.args)

    def prepare(self, serialized):
        directory = Path(self.directory.name)
        snapshot = directory / "model.json"
        result = directory / "model.tables"
        snapshot.write_bytes(serialized)
        process = subprocess.Popen([sys.executable, str(_PREPARER), str(snapshot), str(result)])
        self.preparation = serialized, result, process

    def prepared_model(self, serialized):
        if self.preparation is None:
            return False, None
        snapshot, result, process = self.preparation
        if process.wait() != 0 or serialized != snapshot:
            return False, None
        with result.open("rb") as tables:
            return True, marshal.load(tables)

    def close(self):
        if self.preparation is not None:
            self.preparation[2].wait()
        if self.process.poll() is None:
            self.process.wait()
        if self.tables_process is not None and self.tables_process.poll() is None:
            self.tables_process.wait()
        self.directory.cleanup()


def start_native_bpe_build(*, optimization="-O3", native_tables=False):
    compiler = shutil.which("g++")
    tables_compiler = shutil.which("gcc") if native_tables else None
    if not compiler or not _SOURCE.is_file():
        return None
    if native_tables and (not tables_compiler or not _TABLES_SOURCE.is_file()):
        return None
    return NativeBpeBuild(compiler, optimization, tables_compiler)


def stage_native_bpe_build(tokenizer, build, *, backend=None):
    if type(backend) is Tokenizer and (serialized := _serialized_model(backend)):
        build.prepare(serialized)
    _pending_builds[tokenizer] = (build, weakref.finalize(tokenizer, build.close))


def _take_native_bpe_build(tokenizer):
    if pending := _pending_builds.pop(tokenizer, None):
        build, cleanup = pending
        cleanup.detach()
        return build
    return None


def _serialized_model(backend):
    try:
        return backend.__getstate__() if type(backend) is Tokenizer else backend.to_str().encode()
    except Exception:
        return None


class _TokenBuffer:
    def __init__(self, lib, owner):
        self.lib = lib
        self.owner = owner

    def __del__(self):
        self.lib.bpe_free_tokens(self.owner)


class _EncodeJob(ct.Structure):
    _fields_ = [
        ("text", ct.c_void_p),
        ("offsets", ct.c_void_p),
        ("validity", ct.c_void_p),
        ("row_count", ct.c_size_t),
        ("valid_offset", ct.c_size_t),
        ("lengths", ct.c_void_p),
        ("values", ct.c_void_p),
        ("value_count", ct.c_size_t),
        ("owner", ct.c_void_p),
    ]


class _NativeTables(ct.Structure):
    _fields_ = [
        ("symbols", ct.c_void_p),
        ("offsets", ct.c_void_p),
        ("ids", ct.c_void_p),
        ("rules", ct.c_void_p),
        ("symbol_count", ct.c_uint32),
        ("rule_count", ct.c_uint32),
        ("added_count", ct.c_uint32),
        ("unk", ct.c_uint32),
        ("vocab_size", ct.c_uint32),
        ("byte_ids", ct.c_uint32 * 256),
        ("safe", ct.c_char * 128),
    ]


@contextmanager
def _parse_native_tables(build, serialized, unk, specials, workers):
    build.finish_tables()
    library = ct.CDLL(build.tables_library)
    pointer = ct.POINTER(_NativeTables)
    load = library.bpe_parse_tables
    load.argtypes = [
        ct.c_char_p,
        ct.c_size_t,
        ct.c_char_p,
        ct.POINTER(ct.c_char_p),
        ct.POINTER(ct.c_uint32),
        ct.c_size_t,
        ct.c_size_t,
    ]
    load.restype = pointer
    library.bpe_free_tables.argtypes = [pointer]
    library.bpe_free_tables.restype = None
    strings = (ct.c_char_p * len(specials))(*(token.encode() for token in specials))
    ids = (ct.c_uint32 * len(specials))()
    tables = load(serialized, len(serialized), unk.encode(), strings, ids, len(specials), workers)
    try:
        yield (tables.contents, dict(zip(specials, ids, strict=True))) if tables else (None, None)
    finally:
        library.bpe_free_tables(tables)


class NativeBpe:
    def __init__(self, library: str, data=None):
        self._lib = ct.CDLL(library)
        pointer, u32 = ct.c_void_p, ct.c_uint32
        self._lib.bpe_create.argtypes = [
            pointer,
            pointer,
            pointer,
            u32,
            pointer,
            u32,
            pointer,
            u32,
            ct.c_int,
            ct.c_char_p,
            ct.c_char_p,
            u32,
            ct.c_char_p,
        ]
        self._lib.bpe_create.restype = pointer
        self._lib.bpe_destroy.argtypes = [pointer]
        self._lib.bpe_destroy.restype = None
        self._lib.bpe_free_tokens.argtypes = [pointer]
        self._lib.bpe_free_tokens.restype = None
        self._lib.bpe_encode.argtypes = [
            pointer,
            pointer,
            pointer,
            u32,
            pointer,
            ct.c_size_t,
            ct.c_size_t,
            ct.c_int32,
            pointer,
            ct.POINTER(ct.c_size_t),
            ct.POINTER(pointer),
        ]
        self._lib.bpe_encode.restype = pointer
        self._lib.bpe_encode_parallel.argtypes = [
            pointer,
            ct.POINTER(_EncodeJob),
            ct.c_size_t,
            ct.c_size_t,
            ct.c_size_t,
            ct.c_int32,
        ]
        self._lib.bpe_encode_parallel.restype = ct.c_int
        if data is None:
            return
        tokens, ids, rules, byte_ids, unk, fuse, delimiter, replacement, added, safe = data
        parts = [token.encode() for token in tokens]
        offsets = np.cumsum([0, *map(len, parts)], dtype=np.int32)
        ids = np.asarray(ids, dtype=np.uint32)
        rules = np.frombuffer(rules, dtype=np.uint32)
        byte_ids = np.asarray(byte_ids, dtype=np.uint32)
        self._model = self._lib.bpe_create(
            b"".join(parts),
            offsets.ctypes.data,
            ids.ctypes.data,
            len(ids),
            rules.ctypes.data,
            rules.size // 3,
            byte_ids.ctypes.data,
            unk,
            fuse,
            delimiter.encode(),
            replacement.encode(),
            added,
            safe,
        )

    @classmethod
    def from_tables(cls, library, tables):
        native = cls(library)
        native._model = native._lib.bpe_create(
            tables.symbols,
            tables.offsets,
            tables.ids,
            tables.symbol_count,
            tables.rules,
            tables.rule_count,
            ct.addressof(tables.byte_ids),
            tables.unk,
            True,
            b" ",
            "▁".encode(),
            tables.added_count,
            tables.safe,
        )
        return native

    def __del__(self):
        if model := getattr(self, "_model", None):
            self._lib.bpe_destroy(model)

    def encode(self, strings: pa.StringArray, cap: int, eos: int):
        valid, offsets, text = strings.buffers()
        lengths = np.empty(len(strings), dtype=np.int32)
        count = ct.c_size_t()
        owner = ct.c_void_p()
        address = self._lib.bpe_encode(
            self._model,
            text.address,
            offsets.address + 4 * strings.offset,
            len(strings),
            valid.address if valid else None,
            strings.offset,
            cap,
            eos,
            lengths.ctypes.data,
            ct.byref(count),
            ct.byref(owner),
        )
        return lengths[lengths >= 0], self._token_values(address, count.value, _TokenBuffer(self._lib, owner))

    @staticmethod
    def _token_values(address, count, allocation):
        buffer = pa.foreign_buffer(address, 4 * count, base=allocation) if count else pa.py_buffer(b"")
        return pa.Array.from_buffers(pa.int32(), count, [None, buffer])

    def encode_column(self, column: pa.ChunkedArray, cap: int, eos: int, workers: int, batch_rows: int):
        chunks = [
            chunk.slice(start, batch_rows)
            for chunk in column.iterchunks()
            for start in range(0, len(chunk), batch_rows)
        ]
        if not chunks:
            return []
        lengths = [np.empty(len(strings), dtype=np.int32) for strings in chunks]
        jobs = (_EncodeJob * len(chunks))()
        for job, strings, sizes in zip(jobs, chunks, lengths, strict=True):
            valid, offsets, text = strings.buffers()
            job.text = text.address
            job.offsets = offsets.address + 4 * strings.offset
            job.validity = valid.address if valid else None
            job.row_count = len(strings)
            job.valid_offset = strings.offset
            job.lengths = sizes.ctypes.data
        if not self._lib.bpe_encode_parallel(self._model, jobs, len(jobs), workers, cap, eos):
            raise RuntimeError("Native BPE worker failed to encode the Arrow column")
        output = []
        try:
            for job, sizes in zip(jobs, lengths, strict=True):
                allocation = _TokenBuffer(self._lib, job.owner)
                job.owner = None
                values = self._token_values(job.values, job.value_count, allocation)
                output.append((sizes[sizes >= 0], values))
        finally:
            for job in jobs:
                if job.owner:
                    self._lib.bpe_free_tokens(job.owner)
        return output


class NativeBpeLibrary:
    def __init__(self, library, data, cache_id):
        self.library = library
        self.data = data
        self.cache_id = cache_id

    def load(self):
        return NativeBpe(self.library, self.data)


class LazyNativeTokenizer:
    def __init__(self, path, specials, required_tokens, workers, build, load_hf):
        self.name_or_path = str(path)
        self._load_hf = load_hf
        self._hf = None
        self._specials = specials
        executor = ThreadPoolExecutor(max_workers=1)
        try:
            self._preparation = executor.submit(
                self._prepare, build, path / "tokenizer.json", specials["unk_token"], required_tokens, workers
            )
        finally:
            executor.shutdown(wait=False)

    @staticmethod
    def _prepare(build, path, unk, required_tokens, workers):
        try:
            serialized = path.read_bytes()
            with _parse_native_tables(build, serialized, unk, required_tokens, workers) as (tables, ids):
                if tables is not None:
                    digest = hashlib.sha256(serialized)
                    for source in (_ADAPTER, _SOURCE, _TABLES_SOURCE):
                        digest.update(source.read_bytes())
                    build.finish()
                    return NativeBpe.from_tables(build.library, tables), digest.hexdigest(), ids, tables.vocab_size
                return None
        except (OSError, subprocess.CalledProcessError):
            return None
        finally:
            build.close()

    def load(self):
        result = self._preparation.result()
        return result[0] if result is not None else None

    @property
    def cache_id(self):
        return self._preparation.result()[1]

    def materialize(self):
        self._preparation.result()
        if self._hf is None:
            self._hf = self._load_hf()
        return self._hf

    def __len__(self):
        result = self._preparation.result()
        return result[3] if result is not None else len(self.materialize())

    def __call__(self, *args, **kwargs):
        return self.materialize()(*args, **kwargs)

    def __getattr__(self, name):
        key = name.removesuffix("_id")
        if key in self._specials and (result := self._preparation.result()) is not None:
            token = self._specials[key]
            return result[2][token] if name.endswith("_id") else token
        if name.startswith("__") or name in {"_specials", "_preparation", "_hf"}:
            raise AttributeError(name)
        return getattr(self.materialize(), name)


@contextmanager
def native_bpe_library(backend, *, enabled=True, tokenizer=None):
    build = _take_native_bpe_build(tokenizer) if tokenizer is not None else None
    try:
        serialized = None
        if enabled and not getattr(backend, "encode_special_tokens", False):
            serialized = _serialized_model(backend)
        if serialized:
            prepared, data = build.prepared_model(serialized) if build is not None else (False, None)
            if (
                not prepared
                and (model := parse_model(serialized)) is not None
                and (build is not None or (build := start_native_bpe_build()) is not None)
            ):
                data = model_data(*model)
            if data is not None:
                digest = hashlib.sha256(serialized)
                for source in (_ADAPTER, _SOURCE, _PREPARER):
                    digest.update(source.read_bytes())
                build.finish()
                yield NativeBpeLibrary(build.library, data, digest.hexdigest())
                return
        if build is not None:
            build.close()
            build = None
        yield None
    finally:
        if build is not None:
            build.close()
