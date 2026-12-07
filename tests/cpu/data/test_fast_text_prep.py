"""Equivalence tests for the native o200k_base BPE tokenizer and BFD packer."""

import json
from pathlib import Path

import pytest
from datasets import Dataset
from tokenizers import AddedToken, Regex, Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.data.pipeline.fast_text_prep import (
    O200K_PRETOKENIZER_REGEX,
    build_fast_text_preparer,
    load_fast_text_tokenizer,
)
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset

pytestmark = pytest.mark.cpu


def _make_o200k_tokenizer(tmp_path: Path) -> PreTrainedTokenizerFast:
    """Build a small self-contained o200k_base ByteLevel BPE tokenizer matching HF's ignore_merges schema."""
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
    byte_to_char = {value: chr(char) for value, char in zip(values, chars, strict=True)}

    vocab: dict[str, int] = {byte_to_char[b]: b for b in range(256)}
    # Add multi-byte tokens with ignore_merges=True. Each one is reachable through left-to-right merges whose ranks
    # follow the vocab IDs, as in a real o200k_base tokenizer, so Hugging Face's BPE and a rank-based encoder agree.
    merges: list[tuple[str, str]] = []
    for word in (b"hello", b" world", b"don't", b" the", b"ing", b"123", b"   ", b"\n\n"):
        chars = [byte_to_char[b] for b in word]
        left = chars[0]
        for char in chars[1:]:
            if left + char not in vocab:
                merges.append((left, char))
                vocab[left + char] = len(vocab)
            left += char

    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, ignore_merges=True))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(O200K_PRETOKENIZER_REGEX), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    eos = "<|endoftext|>"
    special = "<|im_start|>"
    tok.add_special_tokens([AddedToken(eos, special=True), AddedToken(special, special=True)])

    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token=eos, pad_token=eos)
    fast.save_pretrained(tmp_path)
    # Ensure tokenizer_config.json has add_bos_token/add_eos_token false
    cfg_path = tmp_path / "tokenizer_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["add_bos_token"] = False
    cfg["add_eos_token"] = False
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    return PreTrainedTokenizerFast.from_pretrained(tmp_path)


def test_fast_text_preparer_matches_hf_and_bfd(tmp_path: Path):
    tokenizer = _make_o200k_tokenizer(tmp_path)
    samples = [
        "hello world! don't stop 123456.",
        "UPPER lower TitleCase's I'M can't've",
        "   leading spaces   \n\n  trailing   ",
        "Unicode: café naïve 日本語 🚀 123",
        "with special <|im_start|> token inside",
        "",
        None,
        "a" * 80,
    ]
    ds = Dataset.from_dict({"text": samples})

    config = PreprocessingConfig(
        model_name_or_path=str(tmp_path),
        mode="text",
        text_field="text",
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        max_length=32,
        tokenizer_backend="hf",
        num_proc=1,
    )
    hf_tok = tokenize_dataset(ds, tokenizer, config, "train")
    expected = coordinated_pack(hf_tok, seq_length=32, strategy="bfd", split="train", num_proc=1)

    preparer = build_fast_text_preparer(tokenizer)
    assert preparer is not None
    fast_ds, kept = preparer.tokenize_and_pack_bfd(
        ds,
        text_field="text",
        max_length=32,
        append_eos=True,
        eos_token_id=tokenizer.eos_token_id,
        num_threads=2,
    )
    assert kept == len(hf_tok)
    assert fast_ds["input_ids"] == expected["input_ids"]
    assert fast_ds["seq_lengths"] == expected["seq_lengths"]
    assert all(len(m) == len(ids) and all(v == 1 for v in m) for m, ids in zip(fast_ds["attention_mask"], fast_ds["input_ids"], strict=True))

    # Also test load_fast_text_tokenizer + lazy backend_tokenizer property
    fast_tok = load_fast_text_tokenizer(str(tmp_path))
    assert fast_tok is not None
    assert len(fast_tok) == len(tokenizer)
    assert fast_tok.eos_token_id == tokenizer.eos_token_id
    assert fast_tok.backend_tokenizer.to_str() == tokenizer.backend_tokenizer.to_str()
