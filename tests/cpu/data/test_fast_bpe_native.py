"""Unit tests for the native Arrow-to-Arrow BPE tokenizer path."""

import pytest
from datasets import Dataset
from tokenizers import Regex, Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.fast_bpe import encode_arrow_text_dataset

_O200K_REGEX = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def _byte_encoder() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs, strict=True)}


def _build_o200k_test_tokenizer(*, ignore_merges: bool = True) -> PreTrainedTokenizerFast:
    enc = _byte_encoder()
    vocab: dict[str, int] = {enc[b]: b for b in range(256)}
    merges: list[tuple[str, str]] = []

    def add_merge(left: bytes, right: bytes) -> None:
        l_str = "".join(enc[b] for b in left)
        r_str = "".join(enc[b] for b in right)
        merges.append((l_str, r_str))
        merged = l_str + r_str
        if merged not in vocab:
            vocab[merged] = len(vocab)

    add_merge(b"'", b"s")
    add_merge(b"'", b"r")
    add_merge(b"'r", b"e")
    add_merge(b"H", b"e")
    add_merge(b"He", b"l")
    add_merge(b"Hel", b"l")
    add_merge(b"Hell", b"o")
    add_merge(b" ", b"w")
    add_merge(b" w", b"o")
    add_merge(b" wo", b"r")
    add_merge(b" wor", b"l")
    add_merge(b" worl", b"d")
    add_merge(b"1", b"2")
    add_merge(b"12", b"3")
    add_merge(b"\n", b"\n")

    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, ignore_merges=ignore_merges))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(_O200K_REGEX), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.add_special_tokens(["<|endoftext|>", "<|return|>"])
    return PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|endoftext|>")


@pytest.mark.cpu
def test_native_arrow_bpe_matches_hf_backend_and_handles_edge_cases():
    tokenizer = _build_o200k_test_tokenizer(ignore_merges=True)
    rows = [
        "Hello world! It's 12345 — café   \n\n  end",
        "Prefix<|endoftext|>Middle<|return|>Suffix",
        "",
        None,
        "UPPER lower TitleCase'RE 9999!!!///\r\n  ",
    ]
    ds = Dataset.from_dict({"text": rows})

    out = encode_arrow_text_dataset(
        ds,
        tokenizer,
        text_field="text",
        max_length=16,
        append_eos=True,
        truncate=False,
        num_threads=2,
    )
    assert out is not None
    assert len(out) == 3

    expected_texts = [r for r in rows if isinstance(r, str) and r]
    expected_encs = tokenizer.backend_tokenizer.encode_batch_fast(expected_texts, add_special_tokens=False)
    for row_out, enc in zip(out, expected_encs, strict=True):
        expected_ids = [*enc.ids, tokenizer.eos_token_id]
        assert row_out["input_ids"] == expected_ids
        assert row_out["attention_mask"] == [1] * len(expected_ids)

    truncated = encode_arrow_text_dataset(
        ds,
        tokenizer,
        text_field="text",
        max_length=5,
        append_eos=True,
        truncate=True,
        num_threads=2,
    )
    assert truncated is not None
    for row_out, enc in zip(truncated, expected_encs, strict=True):
        expected_ids = [*enc.ids[:4], tokenizer.eos_token_id]
        assert row_out["input_ids"] == expected_ids


@pytest.mark.cpu
def test_native_arrow_bpe_falls_back_on_incompatible_tokenizer():
    tokenizer = _build_o200k_test_tokenizer(ignore_merges=False)
    ds = Dataset.from_dict({"text": ["Hello world"]})
    assert (
        encode_arrow_text_dataset(
            ds,
            tokenizer,
            text_field="text",
            max_length=16,
            append_eos=True,
            truncate=False,
            num_threads=2,
        )
        is None
    )
