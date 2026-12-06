"""Native multi-threaded raw-text BPE tokenization and BFD packing for compatible o200k_base tokenizers."""

import atexit
import ctypes
import functools
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
from datasets import Dataset, DatasetInfo, Features, Value
from datasets.table import InMemoryTable
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizer

# Exact o200k_base pre-tokenizer regex (Inkling-2, GPT-OSS, GPT-4o).
O200K_PRETOKENIZER_REGEX = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# Output schema matching _map_text_rows + TRL _pack_bfd.
_PACKED_TEXT_FEATURES = Features(
    {
        "input_ids": [Value("int32")],
        "attention_mask": [Value("int8")],
        "seq_lengths": [Value("int32")],
    }
)

_PACK_BATCH_ROWS = 1000
_PIPELINE_DIR = Path(__file__).resolve().parent
_C_SRC = _PIPELINE_DIR / "_fast_text_prep.c"


@functools.lru_cache(maxsize=1)
def _load_library() -> ctypes.CDLL | None:
    """Compile ``_fast_text_prep.c`` inside a per-process temp dir with the host ``gcc`` (no cross-launch cache)."""
    if not _C_SRC.is_file() or shutil.which("gcc") is None:
        return None
    build_dir = tempfile.mkdtemp(prefix="halo-fast-text-prep-")
    atexit.register(shutil.rmtree, build_dir, True)
    so_path = os.path.join(build_dir, "_fast_text_prep.so")
    try:
        subprocess.run(
            [
                "gcc",
                "-O2",
                "-march=x86-64-v3",
                "-std=c11",
                "-shared",
                "-fPIC",
                "-pthread",
                f"-I{_PIPELINE_DIR}",
                str(_C_SRC),
                "-o",
                so_path,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        lib = ctypes.CDLL(so_path)
    except (OSError, subprocess.SubprocessError):
        return None
    lib.fast_json_strip_vocab_and_merges.restype = ctypes.c_int64
    lib.fast_vocab_create.restype = ctypes.c_void_p
    lib.fast_vocab_create_from_json.restype = ctypes.c_void_p
    lib.fast_vocab_destroy.argtypes = [ctypes.c_void_p]
    lib.fast_tokenize_and_pack_bfd.restype = ctypes.c_void_p
    lib.fast_packed_output_destroy.argtypes = [ctypes.c_void_p]
    return lib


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


def _pack_special_tokens(added_tokens: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    buf = bytearray()
    offsets = np.empty(len(added_tokens) + 1, dtype=np.int64)
    ids = np.empty(len(added_tokens), dtype=np.uint32)
    offsets[0] = 0
    for index, token in enumerate(added_tokens):
        buf.extend(token["content"].encode("utf-8"))
        offsets[index + 1] = len(buf)
        ids[index] = token["id"]
    return np.frombuffer(buf, dtype=np.uint8), offsets, ids


def _pack_vocab_arrays(vocab: dict[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    decode = _byte_decoder()
    buf = bytearray()
    offsets = np.empty(len(vocab) + 1, dtype=np.int64)
    ids = np.empty(len(vocab), dtype=np.uint32)
    offsets[0] = 0
    for index, (token, token_id) in enumerate(vocab.items()):
        buf.extend(bytes(decode[char] for char in token))
        offsets[index + 1] = len(buf)
        ids[index] = token_id
    return np.frombuffer(buf, dtype=np.uint8), offsets, ids


def _find_tokenizer_json_bytes(tokenizer: PreTrainedTokenizer) -> bytes | None:
    candidates = []
    tokenizer_file = getattr(tokenizer, "init_kwargs", {}).get("tokenizer_file")
    if isinstance(tokenizer_file, str):
        candidates.append(tokenizer_file)
    name_or_path = getattr(tokenizer, "name_or_path", None)
    if isinstance(name_or_path, str):
        candidates.append(os.path.join(name_or_path, "tokenizer.json"))
    for path in candidates:
        if os.path.isfile(path):
            with open(path, "rb") as handle:
                return handle.read()
    return None


def _parse_header_spec(lib: ctypes.CDLL, raw_bytes: bytes) -> dict | None:
    """Parse ``tokenizer.json`` without decoding its multi-MB ``vocab`` and ``merges`` arrays in Python."""
    raw_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    out_buf = np.empty(min(len(raw_bytes) + 64, 4 * 1024 * 1024), dtype=np.uint8)
    stripped_len = lib.fast_json_strip_vocab_and_merges(
        raw_arr.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_int64(len(raw_bytes)),
        out_buf.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_int64(len(out_buf)),
    )
    if stripped_len < 0:
        return None
    try:
        return json.loads(bytes(out_buf[:stripped_len]))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None


def _is_compatible_o200k_header(spec: dict) -> bool:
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
        or normalizer is not None
        or pre_tokenizer.get("type") != "Sequence"
    ):
        return False
    pieces = pre_tokenizer.get("pretokenizers", [])
    if len(pieces) != 2:
        return False
    split, byte_level = pieces
    if (
        split.get("type") != "Split"
        or split.get("behavior") != "Isolated"
        or split.get("invert", False)
        or not isinstance(split.get("pattern"), dict)
        or split["pattern"].get("Regex") != O200K_PRETOKENIZER_REGEX
        or byte_level.get("type") != "ByteLevel"
        or byte_level.get("add_prefix_space", False)
        or byte_level.get("use_regex", False)
    ):
        return False
    added_tokens = spec.get("added_tokens", [])
    return not any(
        token.get("normalized", False)
        or token.get("lstrip", False)
        or token.get("rstrip", False)
        or token.get("single_word", False)
        for token in added_tokens
    )


def _resolve_token_string(value: object) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("content"), str):
        return value["content"]
    return None


class FastTextPreparer:
    """Native o200k_base tokenizer + exact BFD packer operating zero-copy on Arrow string columns."""

    def __init__(self, lib: ctypes.CDLL, vocab_handle: int, vocab_size: int, tokenizer_id: str = ""):
        self._lib = lib
        self._vocab_handle = vocab_handle
        self.vocab_size = vocab_size
        self._tokenizer_id = tokenizer_id

    def __del__(self) -> None:
        handle = getattr(self, "_vocab_handle", None)
        if handle:
            self._lib.fast_vocab_destroy(ctypes.c_void_p(handle))
            self._vocab_handle = None

    def tokenize_and_pack_bfd(
        self,
        dataset: Dataset,
        *,
        text_field: str,
        max_length: int,
        append_eos: bool,
        eos_token_id: int | None,
        num_threads: int,
    ) -> tuple[Dataset, int] | None:
        """Returns ``(packed_dataset, kept_rows)``, or ``None`` if the column type is not an Arrow string array."""
        col = dataset.data.column(text_field)
        if not (pa.types.is_string(col.type) or pa.types.is_large_string(col.type)):
            return None
        arr = col.combine_chunks() if col.num_chunks != 1 else col.chunk(0)
        bufs = arr.buffers()
        null_ptr = bufs[0].address if bufs[0] is not None else 0
        off_ptr = bufs[1].address
        data_ptr = bufs[2].address
        is_large = 1 if pa.types.is_large_string(arr.type) else 0
        eos_id = int(eos_token_id) if (append_eos and eos_token_id is not None) else -1

        out_handle = self._lib.fast_tokenize_and_pack_bfd(
            ctypes.c_void_p(self._vocab_handle),
            ctypes.c_void_p(data_ptr),
            ctypes.c_void_p(off_ptr),
            ctypes.c_int(is_large),
            ctypes.c_void_p(null_ptr),
            ctypes.c_int64(arr.offset),
            ctypes.c_int64(len(arr)),
            ctypes.c_int32(eos_id),
            ctypes.c_int32(max_length),
            ctypes.c_int32(_PACK_BATCH_ROWS),
            ctypes.c_int32(max(1, num_threads)),
        )
        if not out_handle:
            return None

        try:
            kept_rows = ctypes.c_int64()
            num_packs = ctypes.c_int64()
            total_tokens = ctypes.c_int64()
            total_seqs = ctypes.c_int64()
            p_ids = ctypes.POINTER(ctypes.c_int32)()
            p_attn = ctypes.POINTER(ctypes.c_int8)()
            p_id_off = ctypes.POINTER(ctypes.c_int32)()
            p_seq = ctypes.POINTER(ctypes.c_int32)()
            p_seq_off = ctypes.POINTER(ctypes.c_int32)()
            self._lib.fast_packed_output_info(
                ctypes.c_void_p(out_handle),
                ctypes.byref(kept_rows),
                ctypes.byref(num_packs),
                ctypes.byref(total_tokens),
                ctypes.byref(total_seqs),
                ctypes.byref(p_ids),
                ctypes.byref(p_attn),
                ctypes.byref(p_id_off),
                ctypes.byref(p_seq),
                ctypes.byref(p_seq_off),
            )
            n_packs = num_packs.value
            n_toks = total_tokens.value
            n_seqs = total_seqs.value
            ids_np = np.ctypeslib.as_array(p_ids, shape=(n_toks,)).copy() if n_toks else np.empty(0, dtype=np.int32)
            attn_np = np.ctypeslib.as_array(p_attn, shape=(n_toks,)).copy() if n_toks else np.empty(0, dtype=np.int8)
            id_off_np = np.ctypeslib.as_array(p_id_off, shape=(n_packs + 1,)).copy()
            seq_np = np.ctypeslib.as_array(p_seq, shape=(n_seqs,)).copy() if n_seqs else np.empty(0, dtype=np.int32)
            seq_off_np = np.ctypeslib.as_array(p_seq_off, shape=(n_packs + 1,)).copy()
            kept = kept_rows.value
        finally:
            self._lib.fast_packed_output_destroy(ctypes.c_void_p(out_handle))

        id_off_arr = pa.array(id_off_np, type=pa.int32())
        input_ids_arr = pa.ListArray.from_arrays(id_off_arr, pa.array(ids_np, type=pa.int32()))
        attn_arr = pa.ListArray.from_arrays(id_off_arr, pa.array(attn_np, type=pa.int8()))
        seq_arr = pa.ListArray.from_arrays(pa.array(seq_off_np, type=pa.int32()), pa.array(seq_np, type=pa.int32()))
        table = pa.table(
            {"input_ids": input_ids_arr, "attention_mask": attn_arr, "seq_lengths": seq_arr},
            schema=_PACKED_TEXT_FEATURES.arrow_schema,
        )
        fingerprint = hashlib.blake2b(
            (
                f"{dataset._fingerprint}:{self._tokenizer_id}:{text_field}:{max_length}:"
                f"{append_eos}:{eos_id}:{self.vocab_size}:{_PACK_BATCH_ROWS}:{n_packs}:{n_toks}:{n_seqs}:{kept}"
            ).encode(),
            digest_size=8,
        ).hexdigest()
        return (
            Dataset(
                InMemoryTable(table),
                info=DatasetInfo(features=_PACKED_TEXT_FEATURES),
                fingerprint=fingerprint,
            ),
            kept,
        )


class FastTextTokenizer:
    """Lightweight tokenizer handle for raw-text BFD bakes backed directly by :class:`FastTextPreparer`."""

    def __init__(
        self,
        preparer: FastTextPreparer,
        *,
        tokenizer_json_path: str,
        total_vocab_size: int,
        eos_token: str | None,
        eos_token_id: int | None,
        pad_token: str | None,
        bos_token: str | None,
    ):
        self.fast_preparer = preparer
        self._tokenizer_json_path = tokenizer_json_path
        self._backend_tokenizer: Tokenizer | None = None
        self._total_vocab_size = total_vocab_size
        self.eos_token = eos_token
        self.eos_token_id = eos_token_id
        self.pad_token = pad_token if pad_token is not None else eos_token
        self.bos_token = bos_token
        self.chat_template = None

    @property
    def backend_tokenizer(self) -> Tokenizer:
        if self._backend_tokenizer is None:
            self._backend_tokenizer = Tokenizer.from_file(self._tokenizer_json_path)
        return self._backend_tokenizer

    def __len__(self) -> int:
        return self._total_vocab_size


def _is_noop_post_processor(post_processor: dict | None) -> bool:
    if post_processor is None or post_processor.get("type") == "ByteLevel":
        return True
    return (
        post_processor.get("type") == "TemplateProcessing"
        and post_processor.get("single") == [{"Sequence": {"id": "A", "type_id": 0}}]
        and not post_processor.get("special_tokens")
    )


def load_fast_text_tokenizer(
    model_name_or_path: str,
    *,
    pad_token: str | None = None,
    eos_token: str | None = None,
    bos_token: str | None = None,
) -> FastTextTokenizer | None:
    """Loads a local unmodified o200k_base ``tokenizer.json`` directly into C++ without ``AutoTokenizer`` overhead."""
    if not os.path.isdir(model_name_or_path):
        return None
    tok_json = os.path.join(model_name_or_path, "tokenizer.json")
    tok_cfg = os.path.join(model_name_or_path, "tokenizer_config.json")
    if not (os.path.isfile(tok_json) and os.path.isfile(tok_cfg)):
        return None
    lib = _load_library()
    if lib is None:
        return None

    with open(tok_cfg, encoding="utf-8") as handle:
        cfg = json.load(handle)
    if cfg.get("add_bos_token") or cfg.get("add_eos_token"):
        return None

    with open(tok_json, "rb") as handle:
        raw_bytes = handle.read()
    spec = _parse_header_spec(lib, raw_bytes)
    if spec is None or not _is_compatible_o200k_header(spec):
        return None
    if not spec.get("model", {}).get("ignore_merges"):
        return None
    if not _is_noop_post_processor(spec.get("post_processor")):
        return None

    added_tokens = spec.get("added_tokens", [])
    special_by_content = {token["content"]: token["id"] for token in added_tokens}
    resolved_eos = eos_token if eos_token is not None else _resolve_token_string(cfg.get("eos_token"))
    resolved_pad = pad_token if pad_token is not None else _resolve_token_string(cfg.get("pad_token"))
    resolved_bos = bos_token if bos_token is not None else _resolve_token_string(cfg.get("bos_token"))
    eos_id = special_by_content.get(resolved_eos) if resolved_eos is not None else None
    if resolved_eos is not None and eos_id is None:
        return None

    s_bytes, s_offsets, s_ids = _pack_special_tokens(added_tokens)
    raw_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    vocab_count = ctypes.c_int64(0)
    handle = lib.fast_vocab_create_from_json(
        raw_arr.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_int64(len(raw_bytes)),
        ctypes.c_int64(0),
        s_bytes.ctypes.data_as(ctypes.c_void_p) if len(s_bytes) else ctypes.c_void_p(0),
        s_offsets.ctypes.data_as(ctypes.c_void_p),
        s_ids.ctypes.data_as(ctypes.c_void_p) if len(s_ids) else ctypes.c_void_p(0),
        ctypes.c_int64(len(added_tokens)),
        ctypes.byref(vocab_count),
    )
    if not handle:
        return None
    total_vocab_size = int(vocab_count.value) + len(added_tokens)
    tok_stat = os.stat(tok_json)
    tokenizer_id = f"{os.path.abspath(tok_json)}:{tok_stat.st_size}:{tok_stat.st_mtime_ns}:{total_vocab_size}"
    preparer = FastTextPreparer(lib, handle, int(vocab_count.value), tokenizer_id=tokenizer_id)
    return FastTextTokenizer(
        preparer,
        tokenizer_json_path=tok_json,
        total_vocab_size=total_vocab_size,
        eos_token=resolved_eos,
        eos_token_id=eos_id,
        pad_token=resolved_pad,
        bos_token=resolved_bos,
    )


def build_fast_text_preparer(tokenizer: PreTrainedTokenizer | FastTextTokenizer) -> FastTextPreparer | None:
    """Returns a :class:`FastTextPreparer` when ``tokenizer`` is an unmodified o200k_base ByteLevel BPE, else None."""
    if isinstance(tokenizer, FastTextTokenizer):
        return tokenizer.fast_preparer
    lib = _load_library()
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if lib is None or backend is None:
        return None

    raw_bytes = _find_tokenizer_json_bytes(tokenizer)
    if raw_bytes is None:
        raw_bytes = backend.to_str().encode("utf-8")

    # Fast header-only parse avoids Python json.loads on 25 MB vocab+merges when ignore_merges=True.
    spec = _parse_header_spec(lib, raw_bytes)
    if spec is None or not _is_compatible_o200k_header(spec):
        return None

    added_tokens = spec.get("added_tokens", [])
    s_bytes, s_offsets, s_ids = _pack_special_tokens(added_tokens)
    if spec.get("model", {}).get("ignore_merges"):
        raw_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        vocab_count = ctypes.c_int64(0)
        handle = lib.fast_vocab_create_from_json(
            raw_arr.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int64(len(raw_bytes)),
            ctypes.c_int64(0),
            s_bytes.ctypes.data_as(ctypes.c_void_p) if len(s_bytes) else ctypes.c_void_p(0),
            s_offsets.ctypes.data_as(ctypes.c_void_p),
            s_ids.ctypes.data_as(ctypes.c_void_p) if len(s_ids) else ctypes.c_void_p(0),
            ctypes.c_int64(len(added_tokens)),
            ctypes.byref(vocab_count),
        )
        if handle and int(vocab_count.value) + len(added_tokens) == len(tokenizer):
            tokenizer_id = hashlib.blake2b(raw_bytes, digest_size=8).hexdigest()
            return FastTextPreparer(lib, handle, int(vocab_count.value), tokenizer_id=tokenizer_id)
        if handle:
            lib.fast_vocab_destroy(ctypes.c_void_p(handle))
        return None

    # Full JSON fallback for tokenizers with explicit merges.
    full_spec = json.loads(raw_bytes)
    model = full_spec.get("model", {})
    if not _merge_ranks_match_ids(model):
        return None
    vocab = model["vocab"]
    if len(vocab) + len(added_tokens) != len(tokenizer):
        return None
    if {token["id"] for token in added_tokens} & set(vocab.values()):
        return None
    v_bytes, v_offsets, v_ids = _pack_vocab_arrays(vocab)
    handle = lib.fast_vocab_create(
        v_bytes.ctypes.data_as(ctypes.c_void_p),
        v_offsets.ctypes.data_as(ctypes.c_void_p),
        v_ids.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_int64(len(vocab)),
        s_bytes.ctypes.data_as(ctypes.c_void_p) if len(s_bytes) else ctypes.c_void_p(0),
        s_offsets.ctypes.data_as(ctypes.c_void_p),
        s_ids.ctypes.data_as(ctypes.c_void_p) if len(s_ids) else ctypes.c_void_p(0),
        ctypes.c_int64(len(added_tokens)),
    )
    if not handle:
        return None
    tokenizer_id = hashlib.blake2b(raw_bytes, digest_size=8).hexdigest()
    return FastTextPreparer(lib, handle, len(vocab), tokenizer_id=tokenizer_id)
