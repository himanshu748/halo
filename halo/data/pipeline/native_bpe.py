"""In-tree C11 Arrow-direct byte-level BPE tokenizer for compatible Tekken/Nemotron tokenizers."""

import atexit
import importlib.util
import json
import logging
import os
import shutil
import subprocess
import sysconfig
import tempfile
import threading
from pathlib import Path

import pyarrow as pa
from datasets import Features, Value
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)

# Row slice cap so each Arrow ListArray chunk stays well within 32-bit list offsets.
_MAX_CHUNK_ROWS = 200_000
_TEXT_ARROW_FEATURES = Features({"input_ids": [Value("int32")], "attention_mask": [Value("int8")]})
_TEXT_ARROW_SCHEMA = _TEXT_ARROW_FEATURES.arrow_schema

_native_module = None
_native_compile_attempted = False
_native_lock = threading.Lock()
_native_warm_thread: threading.Thread | None = None
_warmed_engine: tuple[str, object] | None = None


def _load_native_module():
    global _native_module, _native_compile_attempted
    if _native_compile_attempted:
        return _native_module
    with _native_lock:
        if _native_compile_attempted:
            return _native_module
        _native_compile_attempted = True

        src_dir = Path(__file__).resolve().parent
        src_file = src_dir / "_native_bpe.c"
        if not src_file.is_file() or shutil.which("gcc") is None:
            return None

        build_dir = Path(tempfile.mkdtemp(prefix="halo-native-bpe-"))
        atexit.register(shutil.rmtree, build_dir, True)
        so_path = build_dir / "_native_bpe.so"
        include_dir = sysconfig.get_path("include")
        cmd = [
            "gcc",
            "-O2",
            "-std=c11",
            "-shared",
            "-fPIC",
            "-pthread",
            f"-I{include_dir}",
            f"-I{src_dir}",
            str(src_file),
            "-o",
            str(so_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            logger.warning(f"NativeBPE compilation failed (falling back to HF tokenizer): {result.stderr.strip()}")
            return None

        spec = importlib.util.spec_from_file_location("_native_bpe", str(so_path))
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _native_module = module
        return _native_module


def _warm_worker(model_name_or_path: str | None) -> None:
    global _warmed_engine
    module = _load_native_module()
    if module is None or not isinstance(model_name_or_path, str) or not model_name_or_path:
        return
    candidate = Path(model_name_or_path) / "tokenizer.json"
    if not candidate.is_file():
        return
    try:
        engine = module.NativeBPE(str(candidate).encode("utf-8"), True)
    except (OSError, ValueError):
        return
    _warmed_engine = (str(candidate), engine)


def warm_native_bpe_async(model_name_or_path: str | None = None) -> None:
    """Start compiling the native BPE module (and loading its vocab when local) on a background thread."""
    global _native_warm_thread
    if _native_warm_thread is not None and _native_warm_thread.is_alive():
        return
    thread = threading.Thread(target=_warm_worker, args=(model_name_or_path,), daemon=True)
    _native_warm_thread = thread
    thread.start()


def _token_content(val) -> str | None:
    if isinstance(val, str):
        return val
    if isinstance(val, dict) and isinstance(val.get("content"), str):
        return val["content"]
    return None


class NativeFastTokenizer:
    """Lightweight lazy proxy for local HF BPE directories that avoids Rust tokenizer loading on the native path,
    falling back to ``AutoTokenizer.from_pretrained`` for any non-native attribute or call."""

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
    src_file = Path(__file__).resolve().parent / "_native_bpe.c"
    if not src_file.is_file() or shutil.which("gcc") is None:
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

    warm_native_bpe_async(model_name_or_path)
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


def _resolve_tokenizer_json_source(tokenizer) -> tuple[bytes, bool] | None:
    if isinstance(tokenizer, NativeFastTokenizer):
        return (tokenizer._tokenizer_json_path.encode("utf-8"), True)
    name_or_path = getattr(tokenizer, "name_or_path", None)
    if isinstance(name_or_path, str) and name_or_path:
        candidate = Path(name_or_path) / "tokenizer.json"
        if candidate.is_file():
            return (str(candidate).encode("utf-8"), True)
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        return None
    return (backend.to_str().encode("utf-8"), False)


class NativeBPE:
    """Arrow-direct multi-threaded byte-level BPE encoder."""

    def __init__(self, engine, num_threads: int) -> None:
        self._engine = engine
        self._num_threads = max(1, num_threads)

    def encode_arrow_column(
        self,
        column: pa.ChunkedArray,
        *,
        eos_id: int | None,
        max_length: int,
        append_eos: bool,
        truncate: bool,
    ) -> pa.Table:
        """Encode a string Arrow column into ``input_ids`` (list<int32>) and ``attention_mask`` (list<int8>)."""
        add_eos = append_eos and eos_id is not None
        out_eos = int(eos_id) if add_eos else -1
        cap = (max_length - 1 if add_eos else max_length) if truncate else -1

        raw_blocks: list[tuple[object, object, int, int]] = []
        max_block_toks = 0
        for chunk in column.chunks:
            chunk_len = len(chunk)
            if chunk_len == 0:
                continue
            is_large = pa.types.is_large_string(chunk.type)
            for start in range(0, chunk_len, _MAX_CHUNK_ROWS):
                part = chunk.slice(start, min(_MAX_CHUNK_ROWS, chunk_len - start))
                buffers = part.buffers()
                blocks = self._engine.encode_arrow(
                    buffers[2],
                    buffers[1],
                    is_large,
                    buffers[0],
                    part.offset,
                    len(part),
                    out_eos,
                    cap,
                    self._num_threads,
                )
                for off_buf, ids_buf, kept, ntok in blocks:
                    if ntok > 0x7FFFFFFF:
                        raise OverflowError(
                            f"Tokenized block holds {ntok} tokens, exceeding 32-bit Arrow list offsets; "
                            "split the dataset into smaller shards."
                        )
                    raw_blocks.append((off_buf, ids_buf, kept, ntok))
                    if ntok > max_block_toks:
                        max_block_toks = ntok

        id_chunks: list[pa.Array] = []
        mask_chunks: list[pa.Array] = []
        if raw_blocks:
            ones_arr = pa.Array.from_buffers(
                pa.int8(),
                max_block_toks,
                [None, pa.py_buffer(b"\x01" * max_block_toks)],
            )
            for off_buf, ids_buf, kept, ntok in raw_blocks:
                off_arr = pa.Array.from_buffers(pa.int32(), kept + 1, [None, pa.py_buffer(off_buf)])
                ids_arr = pa.Array.from_buffers(pa.int32(), ntok, [None, pa.py_buffer(ids_buf)])
                id_chunks.append(pa.ListArray.from_arrays(off_arr, ids_arr))
                mask_chunks.append(pa.ListArray.from_arrays(off_arr, ones_arr.slice(0, ntok)))

        return pa.Table.from_arrays(
            [
                pa.chunked_array(id_chunks, type=pa.list_(pa.int32())),
                pa.chunked_array(mask_chunks, type=pa.list_(pa.int8())),
            ],
            schema=_TEXT_ARROW_SCHEMA,
        )


def build_native_bpe(tokenizer, num_threads: int) -> NativeBPE | None:
    """Return a :class:`NativeBPE` when the tokenizer matches the native engine's exact contract, else ``None``."""
    global _warmed_engine
    if _native_warm_thread is not None:
        _native_warm_thread.join()
    source = _resolve_tokenizer_json_source(tokenizer)
    if source is None:
        return None
    payload, is_path = source
    if is_path and _warmed_engine is not None and _warmed_engine[0] == payload.decode("utf-8"):
        engine = _warmed_engine[1]
        _warmed_engine = None
        return NativeBPE(engine, num_threads)
    module = _load_native_module()
    if module is None:
        return None
    try:
        engine = module.NativeBPE(payload, is_path)
    except (OSError, ValueError):
        return None
    return NativeBPE(engine, num_threads)
