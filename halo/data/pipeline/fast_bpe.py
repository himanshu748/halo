"""Compatible byte-level BPEs through tiktoken's native CoreBPE (tiktoken 0.14.0, MIT)."""

import functools
import json
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor

try:
    from halo.data.pipeline import _tiktoken
except ImportError:
    _tiktoken = None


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
    return {chr(char): value for value, char in zip(values, chars)}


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


def _python_nfc_normalizer(rust_normalizer):
    """Use CPython's faster NFC except on codepoints where exhaustive decomposition checks find a difference."""
    unsafe = set()
    for codepoint in range(0x110000):
        if 0xD800 <= codepoint < 0xE000:
            continue
        char = chr(codepoint)
        decomposed = unicodedata.normalize("NFD", char)
        for text in (char, decomposed):
            python = unicodedata.normalize("NFC", text)
            rust = rust_normalizer.normalize_str(text)
            if python != rust:
                unsafe.update(char, decomposed, python, rust)
    python_nfc = functools.partial(unicodedata.normalize, "NFC")
    if not unsafe:
        return python_nfc

    def normalize(text: str) -> str:
        if any(char in text for char in unsafe):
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
