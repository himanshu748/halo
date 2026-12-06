"""Compatible byte-level BPEs through in-tree C11 Arrow-to-Arrow BPE and optional tiktoken."""

import atexit
import ctypes
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
from datasets import Dataset, DatasetInfo, Features, Value
from datasets.table import InMemoryTable
from transformers import AutoTokenizer

try:
    from tiktoken import _tiktoken  # type: ignore[import-not-found]
except ImportError:
    _tiktoken = None

_NATIVE_C_PATH = Path(__file__).with_name("fast_bpe_native.c")
_TEXT_ARROW_FEATURES = Features({"input_ids": [Value("int32")], "attention_mask": [Value("int8")]})
_TEXT_ARROW_SCHEMA = _TEXT_ARROW_FEATURES.arrow_schema
_native_build_dir: tempfile.TemporaryDirectory[str] | None = None
_native_compile_lock = threading.Lock()
_native_compile_thread: threading.Thread | None = None
_native_lib_result: list[ctypes.CDLL | None] = []
_native_preload_lock = threading.Lock()
_native_preload_threads: dict[str, threading.Thread] = {}
_native_preload_engines: dict[str, int] = {}


class _ArrowStringChunk(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("offsets", ctypes.c_void_p),
        ("validity", ctypes.c_void_p),
        ("length", ctypes.c_int64),
        ("array_offset", ctypes.c_int64),
        ("is_large", ctypes.c_int32),
    ]


class _OutputChunkView(ctypes.Structure):
    _fields_ = [
        ("offsets", ctypes.c_void_p),
        ("ids", ctypes.c_void_p),
        ("num_rows", ctypes.c_int64),
        ("num_tokens", ctypes.c_int64),
    ]


class _NativeResultOwner:
    def __init__(self, lib: ctypes.CDLL, handle: int) -> None:
        self._lib = lib
        self._handle = handle

    def __del__(self) -> None:
        if self._handle:
            self._lib.bpe_free_result(self._handle)
            self._handle = None


def _compile_and_load_native_bpe_lib() -> ctypes.CDLL | None:
    global _native_build_dir
    if not _NATIVE_C_PATH.is_file():
        return None
    compiler = shutil.which("gcc") or shutil.which("cc")
    if compiler is None:
        return None
    build_dir = tempfile.TemporaryDirectory(prefix="halo_fast_bpe_")
    _native_build_dir = build_dir
    atexit.register(build_dir.cleanup)
    so_path = os.path.join(build_dir.name, "_fast_bpe_native.so")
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
            so_path,
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    try:
        lib = ctypes.CDLL(so_path)
    except OSError:
        return None
    lib.bpe_load_json.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int]
    lib.bpe_load_json.restype = ctypes.c_void_p
    lib.bpe_free.argtypes = [ctypes.c_void_p]
    lib.bpe_free.restype = None
    lib.bpe_vocab_size.argtypes = [ctypes.c_void_p]
    lib.bpe_vocab_size.restype = ctypes.c_int64
    lib.bpe_encode_arrow_chunks.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(_ArrowStringChunk),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.bpe_encode_arrow_chunks.restype = ctypes.c_void_p
    lib.bpe_result_views.argtypes = [ctypes.c_void_p]
    lib.bpe_result_views.restype = ctypes.POINTER(_OutputChunkView)
    lib.bpe_free_result.argtypes = [ctypes.c_void_p]
    lib.bpe_free_result.restype = None
    return lib


def warm_native_bpe(tokenizer_json_path: str | None = None) -> None:
    """Start per-process compilation (and optional tokenizer JSON preload) on a background thread."""
    global _native_compile_thread
    with _native_compile_lock:
        if _native_compile_thread is None and not _native_lib_result:
            def _run() -> None:
                _native_lib_result.append(_compile_and_load_native_bpe_lib())

            _native_compile_thread = threading.Thread(target=_run, daemon=True)
            _native_compile_thread.start()

    if tokenizer_json_path and os.path.isfile(tokenizer_json_path):
        with _native_preload_lock:
            if tokenizer_json_path not in _native_preload_threads and tokenizer_json_path not in _native_preload_engines:
                def _preload(path: str = tokenizer_json_path) -> None:
                    lib = _load_native_bpe_lib()
                    if lib is None:
                        _native_preload_engines[path] = 0
                        return
                    path_bytes = path.encode("utf-8")
                    eng = lib.bpe_load_json(path_bytes, len(path_bytes), 1)
                    _native_preload_engines[path] = int(eng) if eng else 0

                t = threading.Thread(target=_preload, daemon=True)
                _native_preload_threads[tokenizer_json_path] = t
                t.start()


def _load_native_bpe_lib() -> ctypes.CDLL | None:
    warm_native_bpe()
    thread = _native_compile_thread
    if thread is not None:
        thread.join()
    return _native_lib_result[0] if _native_lib_result else None


def _take_preloaded_engine(tokenizer_json_path: str) -> int:
    with _native_preload_lock:
        t = _native_preload_threads.get(tokenizer_json_path)
    if t is not None:
        t.join()
    with _native_preload_lock:
        _native_preload_threads.pop(tokenizer_json_path, None)
        return _native_preload_engines.pop(tokenizer_json_path, 0)


def _token_content(val) -> str | None:
    if isinstance(val, str):
        return val
    if isinstance(val, dict) and isinstance(val.get("content"), str):
        return val["content"]
    return None


class NativeFastTokenizer:
    """Lightweight proxy for local HF BPE directories that avoids Rust tokenizer loading on the native path,
    lazily materializing ``AutoTokenizer.from_pretrained`` for any non-native attribute or fallback."""

    def __init__(
        self,
        model_name_or_path: str,
        tokenizer_json_path: str,
        *,
        trust_remote_code: bool,
        eos_token: str | None,
        eos_token_id: int | None,
        pad_token: str | None,
        pad_token_id: int | None,
        bos_token: str | None,
        bos_token_id: int | None,
        overrides: tuple[str | None, str | None, str | None],
    ) -> None:
        self.name_or_path = model_name_or_path
        self._tokenizer_json_path = tokenizer_json_path
        self._trust_remote_code = trust_remote_code
        self._overrides = overrides
        self.eos_token = eos_token
        self.eos_token_id = eos_token_id
        self.pad_token = pad_token
        self.pad_token_id = pad_token_id
        self.bos_token = bos_token
        self.bos_token_id = bos_token_id
        self.is_fast = True
        self.init_kwargs = {"tokenizer_file": tokenizer_json_path}
        self._hf = None
        self._vocab_size: int | None = None

    def _ensure_hf(self):
        if self._hf is None:
            hf = AutoTokenizer.from_pretrained(self.name_or_path, trust_remote_code=self._trust_remote_code)
            pad_ov, eos_ov, bos_ov = self._overrides
            if pad_ov:
                hf.pad_token = pad_ov
            if eos_ov:
                hf.eos_token = eos_ov
            if bos_ov:
                hf.bos_token = bos_ov
            if hf.pad_token is None:
                hf.pad_token = hf.eos_token
            self._hf = hf
        return self._hf

    def __len__(self) -> int:
        if self._vocab_size is not None:
            return self._vocab_size
        return len(self._ensure_hf())

    def __call__(self, *args, **kwargs):
        return self._ensure_hf()(*args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._ensure_hf(), name)


def try_load_native_tokenizer(
    model_name_or_path: str,
    *,
    trust_remote_code: bool,
    pad_token: str | None = None,
    eos_token: str | None = None,
    bos_token: str | None = None,
) -> NativeFastTokenizer | None:
    """Return a lazy :class:`NativeFastTokenizer` for local HF BPE directories, or ``None`` to use ``AutoTokenizer``."""
    if not isinstance(model_name_or_path, str) or not os.path.isdir(model_name_or_path):
        return None
    if not _NATIVE_C_PATH.is_file() or (shutil.which("gcc") is None and shutil.which("cc") is None):
        return None
    tok_json = os.path.join(model_name_or_path, "tokenizer.json")
    tok_cfg = os.path.join(model_name_or_path, "tokenizer_config.json")
    if not os.path.isfile(tok_json) or not os.path.isfile(tok_cfg):
        return None
    try:
        with open(tok_cfg, encoding="utf-8") as fh:
            cfg = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None

    decoder = cfg.get("added_tokens_decoder")
    if not isinstance(decoder, dict):
        return None
    tok_to_id: dict[str, int] = {}
    for k, v in decoder.items():
        if isinstance(v, dict) and isinstance(v.get("content"), str):
            try:
                tok_to_id[v["content"]] = int(k)
            except ValueError:
                continue

    eos_tok = eos_token or _token_content(cfg.get("eos_token"))
    pad_tok = pad_token or _token_content(cfg.get("pad_token")) or eos_tok
    bos_tok = bos_token or _token_content(cfg.get("bos_token"))

    eos_id = tok_to_id.get(eos_tok) if eos_tok is not None else None
    pad_id = tok_to_id.get(pad_tok) if pad_tok is not None else None
    bos_id = tok_to_id.get(bos_tok) if bos_tok is not None else None

    if eos_tok is not None and eos_id is None:
        return None
    if pad_tok is not None and pad_id is None:
        return None
    if bos_tok is not None and bos_id is None:
        return None

    warm_native_bpe(tok_json)
    return NativeFastTokenizer(
        model_name_or_path,
        tok_json,
        trust_remote_code=trust_remote_code,
        eos_token=eos_tok,
        eos_token_id=eos_id,
        pad_token=pad_tok,
        pad_token_id=pad_id,
        bos_token=bos_tok,
        bos_token_id=bos_id,
        overrides=(pad_token, eos_token, bos_token),
    )


def encode_arrow_text_dataset(
    dataset: Dataset,
    tokenizer,
    *,
    text_field: str,
    max_length: int,
    append_eos: bool,
    truncate: bool,
    num_threads: int,
) -> Dataset | None:
    """Native multi-threaded Arrow-to-Arrow BPE for compatible byte-level tokenizers; ``None`` to fall back."""
    col = dataset.data.table.column(text_field)
    if not (pa.types.is_string(col.type) or pa.types.is_large_string(col.type)):
        return None

    lib = _load_native_bpe_lib()
    if lib is None:
        return None

    eng = 0
    if isinstance(tokenizer, NativeFastTokenizer):
        eng = _take_preloaded_engine(tokenizer._tokenizer_json_path)
        if not eng:
            path_bytes = tokenizer._tokenizer_json_path.encode("utf-8")
            eng = lib.bpe_load_json(path_bytes, len(path_bytes), 1)
        if eng:
            tokenizer._vocab_size = int(lib.bpe_vocab_size(eng))
    else:
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is None:
            return None
        name_or_path = getattr(tokenizer, "name_or_path", "")
        json_file = os.path.join(name_or_path, "tokenizer.json") if isinstance(name_or_path, str) and name_or_path else ""
        if json_file and os.path.isfile(json_file) and len(tokenizer) == backend.get_vocab_size(with_added_tokens=True):
            path_bytes = json_file.encode("utf-8")
            eng = lib.bpe_load_json(path_bytes, len(path_bytes), 1)
        if not eng:
            spec_bytes = backend.to_str().encode("utf-8")
            eng = lib.bpe_load_json(spec_bytes, len(spec_bytes), 0)
    if not eng:
        return None

    try:
        c_chunks = (_ArrowStringChunk * len(col.chunks))()
        for i, arr in enumerate(col.chunks):
            bufs = arr.buffers()
            c_chunks[i] = _ArrowStringChunk(
                data=bufs[2].address if bufs[2] is not None else 0,
                offsets=bufs[1].address if bufs[1] is not None else 0,
                validity=bufs[0].address if bufs[0] is not None else 0,
                length=len(arr),
                array_offset=arr.offset,
                is_large=1 if pa.types.is_large_string(arr.type) else 0,
            )

        eos_id = tokenizer.eos_token_id
        kept_rows = ctypes.c_int64(0)
        total_tokens = ctypes.c_int64(0)
        num_out = ctypes.c_int64(0)
        max_chunk_tok = ctypes.c_int64(0)
        res_h = lib.bpe_encode_arrow_chunks(
            eng,
            len(col.chunks),
            c_chunks,
            -1 if eos_id is None else int(eos_id),
            1 if (append_eos and eos_id is not None) else 0,
            1 if truncate else 0,
            int(max_length),
            max(1, int(num_threads)),
            ctypes.byref(kept_rows),
            ctypes.byref(total_tokens),
            ctypes.byref(num_out),
            ctypes.byref(max_chunk_tok),
        )
    finally:
        lib.bpe_free(eng)

    owner = _NativeResultOwner(lib, res_h)
    n_out = num_out.value
    if n_out == 0:
        empty_tbl = pa.table(
            {
                "input_ids": pa.array([], type=pa.list_(pa.int32())),
                "attention_mask": pa.array([], type=pa.list_(pa.int8())),
            }
        )
        return Dataset(empty_tbl, info=DatasetInfo(features=_TEXT_ARROW_FEATURES))

    views = lib.bpe_result_views(res_h)
    shared_ones = pa.array(np.ones(max_chunk_tok.value, dtype=np.int8))
    id_chunks = []
    mask_chunks = []
    for i in range(n_out):
        view = views[i]
        off_buf = pa.foreign_buffer(view.offsets, (view.num_rows + 1) * 4, base=owner)
        id_buf = pa.foreign_buffer(view.ids, view.num_tokens * 4, base=owner)
        off_arr = pa.Array.from_buffers(pa.int32(), view.num_rows + 1, [None, off_buf])
        id_arr = pa.Array.from_buffers(pa.int32(), view.num_tokens, [None, id_buf])
        id_chunks.append(pa.ListArray.from_arrays(off_arr, id_arr))
        mask_chunks.append(pa.ListArray.from_arrays(off_arr, shared_ones.slice(0, view.num_tokens)))

    out_tbl = pa.Table.from_arrays(
        [
            pa.chunked_array(id_chunks, type=pa.list_(pa.int32())),
            pa.chunked_array(mask_chunks, type=pa.list_(pa.int8())),
        ],
        schema=_TEXT_ARROW_SCHEMA,
    )
    fingerprint = hashlib.blake2b(
        (
            f"{dataset._fingerprint}:{getattr(tokenizer, 'name_or_path', '')}:{text_field}:"
            f"{eos_id}:{max_length}:{append_eos}:{truncate}:{kept_rows.value}:{total_tokens.value}"
        ).encode(),
        digest_size=8,
    ).hexdigest()
    return Dataset(InMemoryTable(out_tbl), info=DatasetInfo(features=_TEXT_ARROW_FEATURES), fingerprint=fingerprint)


@functools.lru_cache(maxsize=1)
def _byte_decoder() -> dict[str, int]:
    values = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    chars = values[:]
    extra = 0
    for value in range(256):
        if value not in values:
            values.append(value)
            chars.append(256 + extra)
            extra += 1
    return {chr(char): value for value, char in zip(values, chars, strict=True)}


def _merge_ranks_match_ids(model: dict) -> bool:
    if model.get("ignore_merges"):
        return True
    vocab = model["vocab"]
    merges = model.get("merges", [])
    first = len(vocab) - len(merges)
    if first < 0:
        return False
    for index, merge in enumerate(merges):
        parts = merge.split(" ") if isinstance(merge, str) else merge
        if len(parts) != 2 or vocab.get(parts[0] + parts[1]) != first + index:
            return False
    return True


_NFC_UNSAFE = frozenset("\U00011930\U00011935\U00011938")


def _python_nfc_normalizer(rust_normalizer):
    """Use CPython NFC except for its three divergences from the pinned Rust normalizer (Unicode 15.0)."""
    python_nfc = functools.partial(unicodedata.normalize, "NFC")

    def normalize(text: str) -> str:
        if any(char in text for char in _NFC_UNSAFE):
            return rust_normalizer.normalize_str(text)
        return python_nfc(text)

    return normalize


class FastBPE:
    def __init__(self, core, normalizer, special_tokens: dict[str, int], num_threads: int, use_buffer: bool):
        self._core = core
        self._normalizer = normalizer
        self._special_tokens = special_tokens
        self._special_token_ids = set(special_tokens)
        contents = list(special_tokens)
        # HF resolves prefix-overlapping added tokens in declaration order; tiktoken's native matcher can choose another.
        overlapping = {
            token
            for content in contents
            for other in contents
            if other != content and other in content
            for token in (content, other)
        }
        self._overlap_pattern = None
        self._special_pattern = None
        if overlapping:
            self._overlap_pattern = re.compile(
                "|".join(re.escape(content) for content in contents if content in overlapping)
            )
            self._special_pattern = re.compile("|".join(re.escape(content) for content in contents))
        self._executor = ThreadPoolExecutor(max_workers=num_threads)
        self.returns_buffers = use_buffer

    def _encode(self, text: str):
        if self._special_pattern is None or not self._overlap_pattern.search(text):
            if self.returns_buffers:
                return self._core.encode_to_tiktoken_buffer(text, self._special_token_ids)
            return self._core.encode(text, self._special_token_ids)
        matches = list(self._special_pattern.finditer(text))
        encoded = []
        at = 0
        for match in matches:
            encoded.extend(self._core.encode_ordinary(text[at : match.start()]))
            encoded.append(self._special_tokens[match.group()])
            at = match.end()
        encoded.extend(self._core.encode_ordinary(text[at:]))
        return encoded

    def encode_batch(self, texts: list[str]) -> list:
        if self._normalizer is not None:
            texts = [self._normalizer(text) for text in texts]
        return list(self._executor.map(self._encode, texts))


def build_fast_bpe(tokenizer, num_threads: int) -> FastBPE | None:
    if _tiktoken is None:
        return None
    spec = json.loads(tokenizer.backend_tokenizer.to_str())
    model = spec.get("model", {})
    pre_tokenizer = spec.get("pre_tokenizer", {})
    normalizer = spec.get("normalizer")
    if (
        model.get("type") != "BPE"
        or model.get("dropout") is not None
        or model.get("unk_token") is not None
        or model.get("continuing_subword_prefix") not in (None, "")
        or model.get("end_of_word_suffix") not in (None, "")
        or model.get("fuse_unk")
        or model.get("byte_fallback")
        or normalizer not in (None, {"type": "NFC"})
        or pre_tokenizer.get("type") != "Sequence"
    ):
        return None
    pieces = pre_tokenizer.get("pretokenizers", [])
    if len(pieces) != 2:
        return None
    split, byte_level = pieces
    if (
        split.get("type") != "Split"
        or split.get("behavior") != "Isolated"
        or split.get("invert", False)
        or not isinstance(split.get("pattern"), dict)
        or "Regex" not in split["pattern"]
        or byte_level.get("type") != "ByteLevel"
        or byte_level.get("add_prefix_space", False)
        or byte_level.get("use_regex", False)
        or not _merge_ranks_match_ids(model)
    ):
        return None
    added_tokens = spec.get("added_tokens", [])
    if any(
        token.get("normalized", False)
        or token.get("lstrip", False)
        or token.get("rstrip", False)
        or token.get("single_word", False)
        for token in added_tokens
    ):
        return None
    vocab = model["vocab"]
    special_tokens = {token["content"]: token["id"] for token in added_tokens}
    if set(special_tokens.values()) & set(vocab.values()):
        return None
    rust_normalizer = tokenizer.backend_tokenizer.normalizer if normalizer is not None else None
    if rust_normalizer is not None and any(
        rust_normalizer.normalize_str(content) != content for content in special_tokens
    ):
        return None
    normalizer = _python_nfc_normalizer(rust_normalizer) if rust_normalizer is not None else None
    try:
        decode = _byte_decoder()
        ranks = {bytes(decode[char] for char in token): rank for token, rank in vocab.items()}
        core = _tiktoken.CoreBPE(ranks, special_tokens, split["pattern"]["Regex"])
    except (KeyError, TypeError, ValueError):
        return None
    # Buffers avoid list conversion for the merge-rank BPEs, but are slower for tokenizers with an explicit merge list.
    return FastBPE(core, normalizer, special_tokens, num_threads, bool(model.get("ignore_merges")))
