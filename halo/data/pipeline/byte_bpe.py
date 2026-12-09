"""Source-built BPE for offset-free raw-text maps with a compatible byte alphabet and split."""

import contextlib
import ctypes as ct
import functools
import hashlib
import json
import logging
import re
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import local

import multiprocess
import numpy as np
import pyarrow as pa
from tokenizers import Regex, pre_tokenizers
from transformers.models.auto.tokenization_auto import TOKENIZER_MAPPING_NAMES

from halo.data.pipeline.gigatoken_arrow import start_gigatoken_load

logger = logging.getLogger(__name__)

_SOURCE = Path(__file__).with_suffix(".c")
_SPLIT = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_PROPERTIES = (r"\p{L}", r"\p{N}", r"\p{Lu}", r"\p{Lt}", r"\p{Lm}", r"\p{Lo}", r"\p{M}", r"\p{Ll}", r"\s")
_MASK_CALLBACK = ct.CFUNCTYPE(ct.c_int, ct.c_uint32)
_P = ct.c_void_p
_N = ct.c_uint32
_NATIVE_BATCH_ROWS = 1024

_encoders: dict[str, tuple[ct.CDLL, int]] = {}


@functools.lru_cache(maxsize=1)
def _property_probes():
    return [pre_tokenizers.Split(Regex(pattern), behavior="removed") for pattern in _PROPERTIES]


@_MASK_CALLBACK
def _hf_property_mask(codepoint: int) -> int:
    char = chr(codepoint)
    return sum(1 << i for i, probe in enumerate(_property_probes()) if not probe.pre_tokenize_str(char))


def _byte_alphabet() -> dict[int, int]:
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    escaped = iter(range(256, 512))
    return {(value if value in visible else next(escaped)): value for value in range(256)}


def _flatten_strings(strings: list[bytes]) -> tuple[bytes, np.ndarray]:
    offsets = np.empty(len(strings) + 1, dtype=np.uint32)
    offsets[0] = 0
    np.cumsum([len(value) for value in strings], out=offsets[1:])
    return b"".join(strings), offsets


def _compatible_split(state: dict) -> str | None:
    if state.get("normalizer") is not None or state.get("padding") is not None or state.get("truncation") is not None:
        return None
    if (state.get("post_processor") or {}).get("type") not in (None, "ByteLevel"):
        return None
    pre = state.get("pre_tokenizer") or {}
    parts = pre.get("pretokenizers", [])
    if pre.get("type") != "Sequence" or len(parts) != 2:
        return None
    split, byte = parts
    if split != {"type": "Split", "pattern": {"Regex": _SPLIT}, "behavior": "Isolated", "invert": False}:
        return None
    if (
        byte.get("type") != "ByteLevel"
        or byte.get("add_prefix_space") is not False
        or byte.get("use_regex") is not False
    ):
        return None
    model = state["model"]
    if model.get("type") != "BPE" or any(
        model.get(key)
        for key in ("dropout", "unk_token", "continuing_subword_prefix", "end_of_word_suffix", "byte_fallback")
    ):
        return None
    added = state.get("added_tokens", [])
    if any(not item["content"] or type(item["id"]) is not int or not 0 <= item["id"] < 2**31 for item in added):
        return None
    if len({item["content"] for item in added}) != len(added):
        return None
    return split["pattern"]["Regex"]


def _model_buffers(state: dict):
    model = state["model"]
    vocab = model["vocab"]
    alphabet = _byte_alphabet()
    byte_ids = np.empty(256, dtype=np.uint32)
    for character, byte in alphabet.items():
        byte_ids[byte] = vocab[chr(character)]
    translation = dict.fromkeys(range(256), 256) | alphabet
    pieces, offsets = _flatten_strings([word.translate(translation).encode("latin-1") for word in vocab])
    ids = np.fromiter(vocab.values(), dtype=np.uint32, count=len(vocab))
    merges = np.empty((len(model["merges"]), 3), dtype=np.uint32)
    for i, pair in enumerate(model["merges"]):
        left, right = pair.split(" ") if isinstance(pair, str) else pair
        merges[i] = vocab[left], vocab[right], vocab[left + right]
    added = state.get("added_tokens", [])
    specials, special_offsets = _flatten_strings([item["content"].encode() for item in added])
    special_ids = np.array([item["id"] for item in added], dtype=np.int32)
    complex_tokens = np.array(
        [any(item.get(key) for key in ("single_word", "lstrip", "rstrip", "normalized")) for item in added],
        dtype=np.uint8,
    )
    return pieces, offsets, ids, merges, byte_ids, specials, special_offsets, special_ids, complex_tokens


def _load_model(library: ct.CDLL, state: dict, buffers) -> int:
    pieces, offsets, ids, merges, byte_ids, specials, special_offsets, special_ids, complex_tokens = buffers
    return library.byte_bpe_create(
        pieces,
        offsets.ctypes.data,
        ids.ctypes.data,
        len(ids),
        merges.ctypes.data,
        len(merges),
        byte_ids.ctypes.data,
        specials,
        special_offsets.ctypes.data,
        special_ids.ctypes.data,
        complex_tokens.ctypes.data,
        len(special_offsets) - 1,
        state["model"].get("ignore_merges", False),
    )


@contextlib.contextmanager
def compiled_byte_bpe(backend=None, *, model: tuple[bytes, dict] | None = None) -> Iterator[str | None]:
    """An encoder inherited by forked map workers, or None if its semantics or build cannot be supported."""
    with tempfile.TemporaryDirectory(prefix="halo-byte-bpe-") as directory:
        path = str(Path(directory) / "encoder.so")
        key = None
        try:
            if multiprocess.get_start_method() != "fork" or (
                model is None and getattr(backend, "encode_special_tokens", False)
            ):
                yield_native = None
            else:
                if model is None:
                    serialized = backend.to_str().encode()
                    state = json.loads(serialized)
                else:
                    serialized, state = model
                regex = _compatible_split(state)
                yield_native = None
                if regex:
                    source = _SOURCE.read_bytes()
                    signature = hashlib.sha256(source + serialized).hexdigest()
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        build = pool.submit(
                            subprocess.run,
                            [
                                "gcc",
                                "-std=c11",
                                "-O2",
                                "-shared",
                                "-fPIC",
                                str(_SOURCE),
                                "-o",
                                path,
                            ],
                            check=True,
                            capture_output=True,
                            timeout=30,
                        )
                        buffers = _model_buffers(state)
                        build.result()
                    library = ct.CDLL(path)
                    library.byte_bpe_create.argtypes = [
                        ct.c_char_p,
                        _P,
                        _P,
                        _N,
                        _P,
                        _N,
                        _P,
                        ct.c_char_p,
                        _P,
                        _P,
                        _P,
                        _N,
                        ct.c_int,
                    ]
                    library.byte_bpe_create.restype = _P
                    library.byte_bpe_destroy.argtypes = [_P]
                    library.byte_bpe_destroy.restype = None
                    library.byte_bpe_scratch.argtypes = []
                    library.byte_bpe_scratch.restype = _P
                    library.byte_bpe_free_scratch.argtypes = [_P]
                    library.byte_bpe_free_scratch.restype = None
                    library.byte_bpe_take_output.argtypes = [_P]
                    library.byte_bpe_take_output.restype = _P
                    library.byte_bpe_free_output.argtypes = [_P]
                    library.byte_bpe_free_output.restype = None
                    library.byte_bpe_encode.argtypes = [
                        _P,
                        _P,
                        _P,
                        _P,
                        _P,
                        _N,
                        _N,
                        ct.c_int32,
                        ct.c_int32,
                        _MASK_CALLBACK,
                        _P,
                        _P,
                    ]
                    library.byte_bpe_encode.restype = ct.c_int
                    encoder = _load_model(library, state, buffers)
                    if encoder and signature not in _encoders:
                        _encoders[signature] = library, encoder
                        key = yield_native = signature
                    elif encoder:
                        library.byte_bpe_destroy(encoder)
        except (OSError, RuntimeError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
            logger.info("Native byte BPE unavailable (%s); using Hugging Face tokenization", exc)
            yield_native = None
        try:
            yield yield_native
        finally:
            if key is not None:
                library, encoder = _encoders.pop(key)
                library.byte_bpe_destroy(encoder)


class LocalByteBPETokenizer:
    """Use the local fast model for native text batches and load the HF wrapper on demand."""

    def __init__(self, pending, load_hf: Callable):
        self._pending = pending
        self._load_hf = load_hf
        self._hf = None

    def _native(self):
        try:
            return self._pending.result()
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return None

    @property
    def halo_native_valid(self) -> bool:
        return self._native() is not None

    @property
    def model(self):
        native = self._native()
        return native[0] if native is not None else None

    @property
    def eos_token_id(self):
        native = self._native()
        return native[1] if native is not None else self.hugging_face().eos_token_id

    def hugging_face(self):
        if self._hf is None:
            self._hf = self._load_hf()
        return self._hf

    def encode_batch_fast(self, *args, **kwargs):
        return self.hugging_face().backend_tokenizer.encode_batch_fast(*args, **kwargs)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self.hugging_face(), name)

    def __call__(self, *args, **kwargs):
        return self.hugging_face()(*args, **kwargs)

    def __len__(self):
        return len(self.hugging_face())


def _parse_local_byte_bpe(root: Path, config: dict):
    serialized = (root / "tokenizer.json").read_bytes()
    state = json.loads(serialized)
    if state.get("version") != "1.0" or _compatible_split(state) is None:
        return None
    vocab = state["model"]["vocab"]
    next_id = len(vocab)
    for item in state["added_tokens"]:
        expected = vocab.get(item["content"])
        if expected is None:
            expected = next_id
            next_id += 1
        if item["id"] != expected:
            return None
    names = {"bos_token", "eos_token", "pad_token", "unk_token"}
    extras = config.get("extra_special_tokens", [])
    tokens = [config[name] for name in names if config.get(name) is not None]
    added = {item["content"]: item["id"] for item in state["added_tokens"] if item.get("special") is True}
    if any(token not in added or vocab.get(token) != added[token] for token in [*tokens, *extras]):
        return None
    return (serialized, state), added.get(config.get("eos_token"))


def local_eos_token_id(model_path: str) -> int | None:
    """Read a special-token ID from the standard serialized added-token shape without parsing the whole model."""
    root = Path(model_path)
    try:
        config = json.loads((root / "tokenizer_config.json").read_text(encoding="utf-8"))
        token = config.get("eos_token")
        if not isinstance(token, str) or not token:
            return None
        serialized = (root / "tokenizer.json").read_bytes()
        content = json.dumps(token).encode("utf-8")
        pattern = rb'"id"\s*:\s*(\d+)\s*,\s*"content"\s*:\s*' + re.escape(content) + rb"(?=\s*[,}\n])"
        match = re.search(pattern, serialized)
        return int(match.group(1)) if match else None
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None


def load_local_byte_bpe(directory: str, load_hf: Callable) -> LocalByteBPETokenizer | None:
    root = Path(directory)
    model = root / "tokenizer.json"
    if not model.is_file() or any(
        (root / name).exists() for name in ("added_tokens.json", "special_tokens_map.json", "tokenizer.model")
    ):
        return None
    try:
        model_config = json.loads((root / "config.json").read_bytes())
        if (
            model_config.get("auto_map")
            or model_config.get("tokenizer_class") not in (None, "TokenizersBackend")
            or TOKENIZER_MAPPING_NAMES.get(model_config.get("model_type")) != "TokenizersBackend"
        ):
            return None
        config = json.loads((root / "tokenizer_config.json").read_bytes())
        names = {"bos_token", "eos_token", "pad_token", "unk_token"}
        if (
            not isinstance(config, dict)
            or config.get("tokenizer_class") != "TokenizersBackend"
            or config.get("backend") != "tokenizers"
            or config.keys()
            - (names | {"backend", "tokenizer_class", "extra_special_tokens", "model_max_length", "processor_class"})
            or type(config.get("model_max_length", 0)) is not int
        ):
            return None
        extras = config.get("extra_special_tokens", [])
        tokens = [config[name] for name in names if config.get(name) is not None]
        if not isinstance(extras, list) or not all(isinstance(token, str) and token for token in [*tokens, *extras]):
            return None
        start_gigatoken_load(str(root))
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="byte-bpe-parse")
        pending = executor.submit(_parse_local_byte_bpe, root, config)
        executor.shutdown(wait=False)
        tokenizer = LocalByteBPETokenizer(pending, load_hf)
        tokenizer.name_or_path = str(root)
        return tokenizer
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None


class _OwnedOutput:
    def __init__(self, library, scratch):
        self._free = library.byte_bpe_free_output
        self.address = library.byte_bpe_take_output(scratch)

    def __del__(self):
        self._free(self.address)


def _assemble_blocks(blocks):
    if not blocks:
        return None
    count = max(values.size // 4 for _, values in blocks)
    ones = pa.Array.from_buffers(pa.int8(), count, [None, pa.py_buffer(b"\x01" * count)])
    ids, masks = [], []
    for offsets, values in blocks:
        count = values.size // 4
        ids.append(pa.ListArray.from_arrays(offsets, pa.Array.from_buffers(pa.int32(), count, [None, values])))
        masks.append(pa.ListArray.from_arrays(offsets, ones.slice(0, count)))
    return pa.table({"input_ids": pa.chunked_array(ids), "attention_mask": pa.chunked_array(masks)})


def encode_byte_bpe(
    key: str, column: pa.ChunkedArray | pa.StringArray, limit: int, eos: int, backend
) -> pa.Table | None:
    """Read Arrow strings in place; exceptional rows go through the same HF backend."""
    if key not in _encoders or column.type != pa.string():
        return None
    library, encoder = _encoders[key]
    scratch = library.byte_bpe_scratch()
    if not scratch:
        return None
    try:
        chunks = column.chunks if isinstance(column, pa.ChunkedArray) else [column]
        blocks = []
        for chunk in chunks:
            block = _encode_block(library, encoder, scratch, chunk, limit, eos)
            if block is None:
                return None
            blocks.append(_finish_block(block, limit, eos, backend))
        return _assemble_blocks(blocks)
    finally:
        library.byte_bpe_free_scratch(scratch)


def _encode_block(library, encoder, scratch, strings, limit, eos):
    validity, positions, text = strings.buffers()
    offsets = np.empty(len(strings) + 1, dtype=np.int32)
    fallback = np.zeros(len(strings), dtype=np.uint8)
    code = library.byte_bpe_encode(
        encoder,
        scratch,
        text.address,
        positions.address,
        validity.address if validity is not None else None,
        strings.offset,
        len(strings),
        limit,
        eos,
        _hf_property_mask,
        offsets.ctypes.data,
        fallback.ctypes.data,
    )
    if code:
        return None
    if offsets[-1]:
        owner = _OwnedOutput(library, scratch)
        buffer = pa.foreign_buffer(owner.address, int(offsets[-1]) * 4, base=owner)
    else:
        buffer = pa.py_buffer(b"")
    return strings, fallback, offsets, buffer


def _finish_block(block, limit, eos, backend):
    strings, fallback, offsets, buffer = block
    if fallback.any():
        offsets, buffer = _replace_fallback(strings, fallback, offsets, buffer, limit, eos, backend)
    keep = np.append(True, offsets[1:] != offsets[:-1])
    return pa.array(offsets[keep] if not keep.all() else offsets), buffer


def _replace_fallback(strings, fallback, offsets, buffer, limit, eos, backend):
    rows = np.flatnonzero(fallback)
    encoded = backend.encode_batch_fast([strings[int(i)].as_py() for i in rows], add_special_tokens=False)
    replacements = {}
    lengths = np.diff(offsets)
    for row, encoding in zip(rows, encoded, strict=True):
        ids = encoding.ids
        if limit >= 0:
            ids = ids[:limit]
        if eos >= 0:
            ids.append(eos)
        replacements[row] = ids
        lengths[row] = len(ids)
    new_offsets = np.empty_like(offsets)
    new_offsets[0] = 0
    total = np.cumsum(lengths, dtype=np.int64)
    if total[-1] > np.iinfo(np.int32).max:
        raise OverflowError("Tokenized block exceeds Arrow list offsets")
    new_offsets[1:] = total
    output = np.empty(new_offsets[-1], dtype=np.int32)
    values = np.frombuffer(buffer, dtype=np.int32)
    before = 0
    for row, ids in replacements.items():
        output[new_offsets[before] : new_offsets[row]] = values[offsets[before] : offsets[row]]
        output[new_offsets[row] : new_offsets[row + 1]] = ids
        before = row + 1
    output[new_offsets[before] :] = values[offsets[before] :]
    return new_offsets, pa.py_buffer(output)


def encode_threaded_byte_bpe(
    key, column, limit, eos, backend, workers, batch_size=_NATIVE_BATCH_ROWS
) -> pa.Table | None:
    """Encode bounded Arrow batches in parallel, retaining input order."""
    if key not in _encoders or column.type != pa.string():
        return None
    library, encoder = _encoders[key]
    batches = (chunk.slice(start, batch_size) for chunk in column.chunks for start in range(0, len(chunk), batch_size))
    state = local()
    scratches = []

    def init_worker():
        state.scratch = library.byte_bpe_scratch()
        if state.scratch:
            scratches.append(state.scratch)

    def encode(batch):
        if not state.scratch:
            return None
        return _encode_block(library, encoder, state.scratch, batch, limit, eos)

    blocks = []
    try:
        with ThreadPoolExecutor(max_workers=workers, initializer=init_worker) as pool:
            for block in pool.map(encode, batches):
                if block is None:
                    return None
                blocks.append(block)
    finally:
        for scratch in scratches:
            library.byte_bpe_free_scratch(scratch)
    return _assemble_blocks([_finish_block(block, limit, eos, backend) for block in blocks])
