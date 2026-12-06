"""Native C11 Arrow-direct BPE matches the HuggingFace backend token-for-token on supported tokenizers."""

import json

import pyarrow as pa
import pytest
from tokenizers import Regex, Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.native_bpe import NativeFastTokenizer, build_native_bpe, try_load_native_tokenizer

_TEKKEN_REGEX = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def _byte_level_vocab() -> dict[str, int]:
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
    return {chr(char): idx for idx, char in enumerate(chars)}


def _build_tekken_tokenizer(*, ignore_merges: bool = True) -> PreTrainedTokenizerFast:
    vocab = _byte_level_vocab()
    merges = [("t", "h"), ("th", "e"), ("Ġ", "the"), ("h", "e"), ("l", "l"), ("o", "!")]
    next_id = len(vocab)
    for left, right in merges:
        vocab[left + right] = next_id
        next_id += 1
    vocab["<|im_end|>"] = next_id
    vocab["<|im_end|>x"] = next_id + 1

    backend = Tokenizer(BPE(vocab=vocab, merges=merges, ignore_merges=ignore_merges))
    backend.pre_tokenizer = Sequence(
        [
            Split(pattern=Regex(_TEKKEN_REGEX), behavior="isolated", invert=False),
            ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<|im_end|>")
    tokenizer.add_special_tokens({"additional_special_tokens": ["<|im_end|>", "<|im_end|>x"]})
    return tokenizer


@pytest.mark.parametrize("ignore_merges", [True, False])
@pytest.mark.parametrize("truncate", [False, True])
def test_native_bpe_matches_hf_backend_exact(ignore_merges, truncate):
    tokenizer = _build_tekken_tokenizer(ignore_merges=ignore_merges)
    native = build_native_bpe(tokenizer, num_threads=2)
    if native is None:
        pytest.skip("gcc not available in test environment")

    samples = [
        "hello the world! 12345",
        "   multiple   spaces\r\n\nline2  ",
        "CAFÉ naïve résumé 日本語 🚀",
        "prefix<|im_end|>middle<|im_end|>x<|im_end|>suffix",
        "",
        None,
        "   ",
    ]
    col = pa.chunked_array([pa.array(samples, type=pa.string())])
    max_length = 8
    table = native.encode_arrow_column(
        col, eos_id=tokenizer.eos_token_id, max_length=max_length, append_eos=True, truncate=truncate
    )

    kept = [s for s in samples if isinstance(s, str) and s]
    expected_ids = []
    for text in kept:
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        if truncate:
            ids = ids[: max_length - 1]
        expected_ids.append(ids + [tokenizer.eos_token_id])

    assert table.column("input_ids").to_pylist() == expected_ids
    assert table.column("attention_mask").to_pylist() == [[1] * len(ids) for ids in expected_ids]


def test_native_bpe_rejects_unsupported_pre_tokenizer():
    vocab = _byte_level_vocab()
    backend = Tokenizer(BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = ByteLevel(add_prefix_space=True, use_regex=True)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
    assert build_native_bpe(tokenizer, num_threads=1) is None


def test_native_bpe_rejects_normalized_added_token():
    tokenizer = _build_tekken_tokenizer()
    spec = json.loads(tokenizer.backend_tokenizer.to_str())
    spec["added_tokens"][0]["normalized"] = True
    backend = Tokenizer.from_str(json.dumps(spec))
    modified = PreTrainedTokenizerFast(tokenizer_object=backend)
    assert build_native_bpe(modified, num_threads=1) is None


def test_try_load_native_tokenizer_avoids_eager_hf_load(tmp_path):
    tokenizer = _build_tekken_tokenizer()
    tokenizer.save_pretrained(str(tmp_path))

    proxy = try_load_native_tokenizer(str(tmp_path), trust_remote_code=False)
    if proxy is None:
        pytest.skip("gcc not available in test environment")

    assert isinstance(proxy, NativeFastTokenizer)
    assert proxy._hf is None
    assert proxy.eos_token == "<|im_end|>"
    assert proxy.eos_token_id == tokenizer.eos_token_id
    assert proxy.pad_token == "<|im_end|>"
    assert proxy.pad_token_id == tokenizer.eos_token_id

    native = build_native_bpe(proxy, num_threads=2)
    assert native is not None
    # Native path must not materialize the full HF tokenizer.
    assert proxy._hf is None

    col = pa.chunked_array([pa.array(["hello the world!"], type=pa.string())])
    table = native.encode_arrow_column(
        col, eos_id=proxy.eos_token_id, max_length=64, append_eos=True, truncate=False
    )
    expected = tokenizer("hello the world!", add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    assert table.column("input_ids").to_pylist() == [expected]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
