"""Compare native Arrow tokenization against the same live Hugging Face BPE."""

import json
from itertools import product

import pyarrow as pa
import pytest
from datasets import Dataset
from tokenizers import AddedToken, Regex, Tokenizer, models, normalizers, pre_tokenizers

from halo.data.pipeline.byte_bpe import _SPLIT, compiled_byte_bpe, encode_byte_bpe, encode_threaded_byte_bpe
from halo.data.preprocessed import prepare_dataset_tool
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.prepare_dataset_tool import load_tokenizer
from halo.data.preprocessed.tokenization import tokenize_dataset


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


def test_native_byte_bpe_refuses_live_tokenizer_that_splits_special_tokens():
    backend = _backend()
    backend.encode_special_tokens = True
    with compiled_byte_bpe(backend) as key:
        assert key is None


def test_native_split_matches_regex_at_unicode_and_whitespace_boundaries():
    chars = ["A", "a", " ", "\r", "\n", "\t", "\u0085", "\u001c", "٢", "ǅ", "ʰ", "文", "\u0301", "!", "/", "👨"]
    rows = ["".join(chars) for chars in product(chars, repeat=3)]
    byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    substrings = {row[i:j] for row in rows for i in range(len(row)) for j in range(i + 1, len(row) + 1)}
    pieces = set(byte_level.alphabet()) | {byte_level.pre_tokenize_str(piece)[0][0] for piece in substrings}
    backend = Tokenizer(models.BPE({piece: i for i, piece in enumerate(sorted(pieces))}, [], ignore_merges=True))
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Split(Regex(_SPLIT), behavior="isolated"), byte_level]
    )
    expected = [encoding.ids for encoding in backend.encode_batch_fast(rows, add_special_tokens=False)]
    with compiled_byte_bpe(backend) as key:
        assert key is not None
        table = encode_byte_bpe(key, pa.array(rows), -1, -1, None)
        assert table is not None
        assert table["input_ids"].to_pylist() == expected


def test_native_arrow_blocks_share_mask_and_own_ids_after_encoder_teardown():
    backend = _backend()
    rows = ["aaaa", "aa aaa", "a" * 1500, "Aa", "abc<x>"]
    with compiled_byte_bpe(backend) as key:
        assert key is not None
        table = encode_threaded_byte_bpe(key, pa.chunked_array([rows]), -1, -1, backend, workers=1, batch_size=1)
        assert table is not None
        assert len({chunk.values.buffers()[1].address for chunk in table["attention_mask"].chunks}) == 1
    expected = [item.ids for item in backend.encode_batch_fast(rows, add_special_tokens=False)]
    assert table["input_ids"].to_pylist() == expected
    assert table["attention_mask"].to_pylist() == [[1] * len(ids) for ids in expected]


def test_local_native_tokenizer_defers_only_complex_added_matches(tmp_path, monkeypatch):
    backend = _backend()
    backend.add_tokens(
        [
            AddedToken("世界", normalized=False),
            AddedToken("a<x>", normalized=False),
            AddedToken(" strip ", lstrip=True, rstrip=True, single_word=True),
        ]
    )
    backend.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "mistral3"}))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "TokenizersBackend", "backend": "tokenizers"})
    )
    config = PreprocessingConfig(model_name_or_path=str(tmp_path), mode="text", pack_sequences=True, num_proc=2)
    real_loader = prepare_dataset_tool._load_hf_tokenizer
    calls = []
    deferred = []

    class RecordedBackend:
        def encode_batch_fast(self, rows, **kwargs):
            deferred.extend(rows)
            return backend.encode_batch_fast(rows, **kwargs)

    def load_hf(config):
        calls.append(config.model_name_or_path)

        class Fallback:
            backend_tokenizer = RecordedBackend()

        return Fallback()

    monkeypatch.setattr(prepare_dataset_tool, "_load_hf_tokenizer", load_hf)
    tokenizer = load_tokenizer(config)
    plain = ["aa<x><x>", "世界<x>世界", "foo a<x> 👨\r\n", "aaa"]
    complex_row = "foo    strip    世界"
    for rows in (plain, [plain[0], complex_row, *plain[1:]]):
        result = tokenize_dataset(Dataset.from_dict({"text": rows}), tokenizer, config)
        expected = [encoding.ids for encoding in backend.encode_batch_fast(rows, add_special_tokens=False)]
        assert result.to_dict() == {"input_ids": expected, "attention_mask": [[1] * len(ids) for ids in expected]}
        assert deferred == ([complex_row] if complex_row in rows else [])
        assert calls == ([str(tmp_path)] if deferred else [])

    live = real_loader(config).backend_tokenizer
    rows = [*plain, complex_row]
    assert [encoding.ids for encoding in live.encode_batch_fast(rows, add_special_tokens=False)] == [
        encoding.ids for encoding in backend.encode_batch_fast(rows, add_special_tokens=False)
    ]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
