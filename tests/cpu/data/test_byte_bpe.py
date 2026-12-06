"""Compare native Arrow tokenization against the same live Hugging Face BPE."""

import pyarrow as pa
import pytest
from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers

from halo.data.pipeline.byte_bpe import _SPLIT, compiled_byte_bpe, encode_byte_bpe, encode_threaded_byte_bpe


def _backend():
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {symbol: i for i, symbol in enumerate(alphabet + ["aa", "aaa", "aaaa", "a!", "Ġa", "Ġaaa", "AA", "Aa"])}
    merges = [("a", "a"), ("aa", "a"), ("aa", "aa"), ("a", "!"), ("Ġ", "a"), ("Ġ", "aaa"), ("A", "A"), ("A", "a")]
    backend = Tokenizer(models.BPE(vocab, merges, ignore_merges=True))
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(_SPLIT), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.add_special_tokens(["<x>", "<x><x>"])
    return backend


def test_native_byte_bpe_preserves_ids_masks_and_row_order():
    backend = _backend()
    rows = [
        None,
        "",
        "  ",
        "aa aaa a!",
        "İ́CamelCase٢",
        "世界 and 日本語",
        "👨‍👩‍👧\u200b",
        "ñ\r\n\t a\u2028/xxx",
        "abc<x><x>cba<x>",
        "a" * 333,
        "\0bſᲉ𝔘",
        " Aa AAAa aaa aaa aaAa Aa2Aa3",
        " AAé Aa\u0301 aaa aaa",
    ]
    chunks = pa.chunked_array([pa.array(["prefix", *rows[:5]]).slice(1), pa.array(rows[5:])])
    with compiled_byte_bpe(backend) as key:
        assert key is not None
        for cap, eos in [(-1, -1), (4, 2), (0, 2)]:
            result = encode_byte_bpe(key, chunks, cap, eos, backend)
            expected = []
            for encoding in backend.encode_batch_fast([row for row in rows if row], add_special_tokens=False):
                ids = encoding.ids if cap < 0 else encoding.ids[:cap]
                if eos >= 0:
                    ids.append(eos)
                if ids:
                    expected.append(ids)
            assert result.to_pydict() == {
                "input_ids": expected,
                "attention_mask": [[1] * len(ids) for ids in expected],
            }
            assert result.schema.types == [pa.list_(pa.int32()), pa.list_(pa.int8())]
            threaded = encode_threaded_byte_bpe(key, chunks, cap, eos, backend, workers=3, batch_size=2)
            assert threaded.equals(result)


def test_native_byte_bpe_refuses_normalizer():
    backend = _backend()
    backend.normalizer = normalizers.NFC()
    with compiled_byte_bpe(backend) as key:
        assert key is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
