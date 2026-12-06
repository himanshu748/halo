"""Multi-threaded Arrow-direct byte-level BPE tokenizer compiled from in-tree C11 source."""

import atexit
import importlib.util
import logging
import shutil
import subprocess
import sysconfig
import tempfile
import threading
from pathlib import Path

import pyarrow as pa

logger = logging.getLogger(__name__)

# Row slice cap so each Arrow ListArray chunk stays well within 32-bit list offsets.
_MAX_CHUNK_ROWS = 200_000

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


def _resolve_tokenizer_json_source(tokenizer) -> tuple[bytes, bool] | None:
    name_or_path = getattr(tokenizer, "name_or_path", None)
    if isinstance(name_or_path, str) and name_or_path:
        candidate = Path(name_or_path) / "tokenizer.json"
        if candidate.is_file():
            return str(candidate).encode("utf-8"), True
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        return None
    return backend.to_str().encode("utf-8"), False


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

        id_chunks: list[pa.Array] = []
        mask_chunks: list[pa.Array] = []
        for chunk in column.chunks:
            chunk_len = len(chunk)
            if chunk_len == 0:
                continue
            is_large = pa.types.is_large_string(chunk.type)
            for start in range(0, chunk_len, _MAX_CHUNK_ROWS):
                part = chunk.slice(start, min(_MAX_CHUNK_ROWS, chunk_len - start))
                buffers = part.buffers()
                off_bytes, ids_bytes, mask_bytes, out_is_64, kept, ntok = self._engine.encode_arrow(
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
                if kept == 0:
                    continue
                if out_is_64:
                    raise OverflowError(
                        f"Tokenized chunk holds {ntok} tokens, exceeding 32-bit Arrow list offsets; "
                        "split the dataset into smaller shards."
                    )
                off_arr = pa.Array.from_buffers(pa.int32(), kept + 1, [None, pa.py_buffer(off_bytes)])
                ids_arr = pa.Array.from_buffers(pa.int32(), ntok, [None, pa.py_buffer(ids_bytes)])
                mask_arr = pa.Array.from_buffers(pa.int8(), ntok, [None, pa.py_buffer(mask_bytes)])
                id_chunks.append(pa.ListArray.from_arrays(off_arr, ids_arr))
                mask_chunks.append(pa.ListArray.from_arrays(off_arr, mask_arr))

        return pa.table(
            {
                "input_ids": pa.chunked_array(id_chunks, type=pa.list_(pa.int32())),
                "attention_mask": pa.chunked_array(mask_chunks, type=pa.list_(pa.int8())),
            }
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
