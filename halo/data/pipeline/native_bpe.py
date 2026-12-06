"""Source-built batch encoder for literal-replacement BPE tokenizers."""

import ctypes as ct
import hashlib
import json
import shutil
import subprocess
import weakref
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa

_ABSENT = (1 << 32) - 1
_ADAPTER = Path(__file__)
_SOURCE = _ADAPTER.with_suffix(".cpp")
_pending_builds = weakref.WeakKeyDictionary()


class NativeBpeBuild:
    def __init__(self, compiler):
        self.directory = TemporaryDirectory(prefix="halo-bpe-")
        self.library = str(Path(self.directory.name) / "bpe.so")
        try:
            self.process = subprocess.Popen(
                [compiler, "-std=c++20", "-O3", "-march=native", "-shared", "-fPIC", str(_SOURCE), "-o", self.library]
            )
        except BaseException:
            self.directory.cleanup()
            raise

    def finish(self):
        if status := self.process.wait():
            raise subprocess.CalledProcessError(status, self.process.args)

    def close(self):
        if self.process.poll() is None:
            self.process.wait()
        self.directory.cleanup()


def start_native_bpe_build():
    compiler = shutil.which("g++")
    return NativeBpeBuild(compiler) if compiler and _SOURCE.is_file() else None


def stage_native_bpe_build(tokenizer, build):
    _pending_builds[tokenizer] = (build, weakref.finalize(tokenizer, build.close))


def _take_native_bpe_build(tokenizer):
    if pending := _pending_builds.pop(tokenizer, None):
        build, cleanup = pending
        cleanup.detach()
        return build
    return None


def _model_options(backend, state):
    model = state["model"]
    post = state["post_processor"]
    normalizer = state["normalizer"] or {}
    split = state["pre_tokenizer"] or {}
    delimiter = normalizer.get("pattern", {}).get("String")
    replacement = normalizer.get("content")
    if (
        model.get("type") != "BPE"
        or model.get("dropout") is not None
        or model.get("ignore_merges")
        or model.get("continuing_subword_prefix")
        or model.get("end_of_word_suffix")
        or state["truncation"]
        or state["padding"]
        or getattr(backend, "encode_special_tokens", False)
        or (
            post is not None
            and (
                post.get("type") != "TemplateProcessing"
                or post.get("single") != [{"Sequence": {"id": "A", "type_id": 0}}]
            )
        )
        or normalizer.get("type") != "Replace"
        or not delimiter
        or not isinstance(replacement, str)
        or not replacement
        or "\0" in delimiter + replacement
        or (
            split
            and split
            != {"type": "Split", "pattern": {"String": delimiter}, "behavior": "MergedWithPrevious", "invert": False}
        )
        or len(delimiter) != 1
        or delimiter in replacement
    ):
        return None
    return delimiter, replacement


def _model_data(model, added_tokens, delimiter, replacement):
    vocab = model["vocab"]
    unk = vocab.get(model.get("unk_token"))
    if unk is None or len(set(vocab.values())) != len(vocab) or any(not 0 <= i < (1 << 31) for i in vocab.values()):
        return None
    symbols = [(token, idx) for token, idx in vocab.items() if len(token) == 1]
    for token in added_tokens:
        content, idx = token["content"], token["id"]
        if (
            not content
            or not 0 <= idx < (1 << 31)
            or any(token[k] for k in ("single_word", "lstrip", "rstrip", "normalized"))
        ):
            return None
        symbols.append((content, idx))
    rules = []
    blocked = set()
    can_split = len(replacement) == 1 and replacement in vocab
    fallback_symbols = {f"<0x{i:02X}>" for i in range(256)} if model["byte_fallback"] else set()
    fallback_symbols.add(model.get("unk_token"))
    for left, right in model["merges"]:
        merged = left + right
        try:
            rules.append((vocab[left], vocab[right], vocab[merged]))
        except KeyError:
            return None
        if left in fallback_symbols or right in fallback_symbols or merged in fallback_symbols:
            can_split = False
        if can_split:
            index = merged.find(replacement, 1)
            while index >= 0:
                blocked.add(merged[index - 1])
                index = merged.find(replacement, index + 1)
    byte_ids = [vocab.get(f"<0x{i:02X}>", _ABSENT) for i in range(256)] if model["byte_fallback"] else [_ABSENT] * 256
    if model["byte_fallback"] and _ABSENT in byte_ids:
        return None
    # The first merge crossing a split would produce a surface containing its adjacent pair.
    safe = bytes(i for i in range(1, 128) if can_split and chr(i) not in blocked and chr(i) != replacement)
    tokens, ids = zip(*symbols, strict=True) if symbols else ((), ())
    return (
        tokens,
        ids,
        rules,
        byte_ids,
        unk,
        model["fuse_unk"],
        delimiter,
        replacement,
        len(added_tokens),
        safe,
    )


class _TokenBuffer:
    def __init__(self, lib, owner):
        self.lib = lib
        self.owner = owner

    def __del__(self):
        self.lib.bpe_free_tokens(self.owner)


class NativeBpe:
    def __init__(self, library: str, data):
        tokens, ids, rules, byte_ids, unk, fuse, delimiter, replacement, added, safe = data
        parts = [token.encode() for token in tokens]
        offsets = np.cumsum([0, *map(len, parts)], dtype=np.int32)
        ids = np.asarray(ids, dtype=np.uint32)
        rules = np.asarray(rules, dtype=np.uint32)
        byte_ids = np.asarray(byte_ids, dtype=np.uint32)
        self._lib = ct.CDLL(library)
        pointer, u32 = ct.c_void_p, ct.c_uint32
        self._lib.bpe_create.argtypes = [
            ct.c_char_p,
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
        self._model = self._lib.bpe_create(
            b"".join(parts),
            offsets.ctypes.data,
            ids.ctypes.data,
            len(ids),
            rules.ctypes.data,
            len(rules),
            byte_ids.ctypes.data,
            unk,
            fuse,
            delimiter.encode(),
            replacement.encode(),
            added,
            safe,
        )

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
        allocation = _TokenBuffer(self._lib, owner)
        buffer = pa.foreign_buffer(address, 4 * count.value, base=allocation) if count.value else pa.py_buffer(b"")
        values = pa.Array.from_buffers(pa.int32(), count.value, [None, buffer])
        return lengths[lengths >= 0], values


class NativeBpeLibrary:
    def __init__(self, library, data, cache_id):
        self.library = library
        self.data = data
        self.cache_id = cache_id

    def load(self):
        return NativeBpe(self.library, self.data)


@contextmanager
def native_bpe_library(backend, *, enabled=True, tokenizer=None):
    build = _take_native_bpe_build(tokenizer) if tokenizer is not None else None
    try:
        if not enabled or not callable(getattr(backend, "to_str", None)):
            yield None
            return
        try:
            serialized = backend.to_str()
            state = json.loads(serialized)
        except Exception:
            yield None
            return
        options = _model_options(backend, state)
        if options is None or (build is None and (build := start_native_bpe_build()) is None):
            yield None
            return
        data = _model_data(state["model"], state["added_tokens"], *options)
        if data is None:
            yield None
            return
        digest = hashlib.sha256(serialized.encode())
        digest.update(_ADAPTER.read_bytes())
        digest.update(_SOURCE.read_bytes())
        build.finish()
        yield NativeBpeLibrary(build.library, data, digest.hexdigest())
    finally:
        if build is not None:
            build.close()
