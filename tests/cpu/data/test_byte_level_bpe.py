"""ByteLevel BPE against HF across tokenization and the saved text bake."""

import json
import random
import subprocess
from dataclasses import replace
from threading import Event

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, Features, List, Value, load_from_disk
from datasets.table import InMemoryTable
from tokenizers import AddedToken, Regex, Tokenizer, models, pre_tokenizers, processors

from halo.data.pipeline import bpe_engine
from halo.data.pipeline.bpe_engine import load_byte_level_bpe
from halo.data.preprocessed import prepare_dataset_tool
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.prepare_dataset_tool import PrepareDatasetArguments, load_input_dataset, load_tokenizer
from halo.data.preprocessed.text_tokenizer import LocalTextTokenizer
from halo.data.preprocessed.tokenization import tokenize_dataset

_PATTERNS = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+"
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+|"
    r" ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s",
)
_TEXTS = [
    None,
    "",
    "   ",
    "abc abcd aaaaa baab",
    "Café ǅ ʼ əK ",
    "日本語かな한글 العربية हिन्दी \U0001fae9",
    "🍕 👨‍👩‍👧‍👦 ©️",
    "４٤𝟜٥ 𐌒 ع٤\0",
    "IT'S Mary's they're A'ſ He'LL WE’RE",
    " \t\r\n //\r\n// 👍\r\r  x\u0085y\u2028z\u200b",
    "a<|x|><|x|>a",
    "<|x|>b<|x|><|end|>",
    "<|x",
    "prefix<|x|>tail",
]


def _write_tokenizer(path, pattern: str, *, ignore_merges: bool, legacy: bool = False) -> Tokenizer:
    vocab = {token: i for i, token in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    for token in ("ab", "bc", "abc", "aa", "Ġa"):
        vocab[token] = len(vocab)
    merges = [("b", "c"), ("a", "b"), ("a", "bc"), ("a", "a"), ("Ġ", "a")]
    byte = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    for phrase in ("A'ſ", "ǅ中", " 中", "🍕 ", "٢٤", "Ⅹ٢", "a\u0085", "  x", "\r\n", "\n/", "//\r"):
        ((encoded, _),) = byte.pre_tokenize_str(phrase)
        for i in range(1, len(encoded)):
            token = encoded[: i + 1]
            if token not in vocab:
                vocab[token] = len(vocab)
                merges.append((encoded[:i], encoded[i]))
    hf = Tokenizer(models.BPE(vocab, merges, ignore_merges=ignore_merges))
    hf.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    end = "<|end|>"
    hf.add_special_tokens(
        [AddedToken(value, special=True, normalized=False) for value in ("<|x", "<|x|>", "x|>", end)]
    )
    hf.post_processor = processors.TemplateProcessing(single=f"{end} $A", special_tokens=[(end, hf.token_to_id(end))])
    data = json.loads(hf.to_str())
    if legacy:
        data["model"]["merges"] = [" ".join(pair) for pair in data["model"]["merges"]]
    (path / "tokenizer.json").write_text(json.dumps(data), encoding="utf-8")
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "TokenizersBackend", "eos_token": end, "model_max_length": 4096}),
        encoding="utf-8",
    )
    return hf


@pytest.mark.parametrize("pattern", _PATTERNS, ids=["o200k", "llama3", "cl100k"])
@pytest.mark.parametrize("ignore_merges", [False, True])
def test_native_bpe_matches_hf_for_unicode_merges_and_specials(tmp_path, pattern, ignore_merges):
    hf = _write_tokenizer(tmp_path, pattern, ignore_merges=ignore_merges, legacy=not ignore_merges)
    engine = load_byte_level_bpe(tmp_path / "tokenizer.json")
    assert engine is not None
    rng = random.Random(123)
    alphabet = "a abbcABC'ſǅ中ḬⅩ٢\U0001fae9😃́、\0\r\n\t/\u0085\u2028\u200b𝟜"
    texts = _TEXTS + ["".join(rng.choices(alphabet, k=rng.randrange(1, 80))) for _ in range(500)]
    chunks = pa.chunked_array(
        [
            pa.array(["ignored", *texts[:9]], type=pa.large_string()).slice(1),
            pa.array(texts[9:], type=pa.large_string()),
        ]
    )
    for cap, append in [(None, False), (None, True), (15, True), (0, True)]:
        eos = hf.token_to_id("<|end|>") if append else None
        out = engine.encode(chunks, threads=2, cap=cap, eos=eos)
        ids = [
            encoding.ids[:cap] + ([eos] if append else [])
            for encoding in hf.encode_batch([text for text in texts if text], add_special_tokens=False)
        ]
        assert out is not None
        assert out["input_ids"].type == pa.list_(pa.int32())
        assert out["attention_mask"].type == pa.list_(pa.int8())
        assert out["input_ids"].to_pylist() == ids
        assert out["attention_mask"].to_pylist() == [[1] * len(row) for row in ids]


def test_parquet_text_bake_packs_saves_and_reloads(tmp_path, monkeypatch):
    _write_tokenizer(tmp_path, _PATTERNS[0], ignore_merges=True)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    parquet = tmp_path / "text.parquet"
    pq.write_table(pa.table({"text": _TEXTS, "labels": list(range(len(_TEXTS)))}), parquet, row_group_size=4)
    args = PrepareDatasetArguments(input=str(parquet), output=str(tmp_path / "out"))
    dataset = load_input_dataset(args)["train"]
    assert isinstance(dataset.data, InMemoryTable)
    assert dataset["text"][:] == _TEXTS
    config = PreprocessingConfig(
        model_name_or_path=str(tmp_path),
        mode="text",
        max_length=16,
        num_proc=2,
        pack_sequences=True,
    )
    native = load_tokenizer(config)
    assert type(native) is LocalTextTokenizer
    assert native.eos_token_id == native.pad_token_id
    assert native.native_bpe is not None
    hf = load_tokenizer(replace(config, trust_remote_code=True))
    indexed = dataset.select([7, 3, 2, 5, 1, 4, 0])
    for source in (dataset, indexed):
        for packed in (False, True):
            mode = replace(config, pack_sequences=packed)
            result = tokenize_dataset(source, native, mode)
            assert result.features == Features(
                {"input_ids": List(Value("int32")), "attention_mask": List(Value("int8"))}
            )
            assert result[:] == tokenize_dataset(source, hf, mode)[:]
    path = tmp_path / "out"
    expected = preprocess_dataset(dataset, hf, config)["train"]
    preprocess_dataset(dataset, native, config, output_dir=str(path))
    baked = load_from_disk(path)["train"]
    assert isinstance(baked, Dataset)
    assert set(baked.features) == {"input_ids", "seq_lengths"}
    assert baked[:] == expected[:]
    assert native.backend_tokenizer.to_str() == hf.backend_tokenizer.to_str()
    assert native.native_bpe is None
    assert native("Hello", add_special_tokens=False) == hf("Hello", add_special_tokens=False)


def test_native_build_retries_without_host_cpu_flags(tmp_path, monkeypatch):
    compile_source = subprocess.run
    attempts = []

    def reject_native(args, **kwargs):
        attempts.append(args)
        if "-march=native" in args:
            raise subprocess.CalledProcessError(1, args)
        return compile_source(args, **kwargs)

    monkeypatch.setattr(bpe_engine.subprocess, "run", reject_native)
    assert bpe_engine._load_library(str(tmp_path)) is not None
    assert len(attempts) == 2
    assert "-march=native" in attempts[0] and "-march=native" not in attempts[1]


def test_local_tokenizer_initializes_without_blocking_input_load(tmp_path, monkeypatch):
    _write_tokenizer(tmp_path, _PATTERNS[0], ignore_merges=True)
    started, release = Event(), Event()

    def unavailable(path):
        started.set()
        assert release.wait(5)
        return None

    monkeypatch.setattr(prepare_dataset_tool, "load_byte_level_bpe", unavailable)
    config = PreprocessingConfig(model_name_or_path=str(tmp_path), mode="text")
    try:
        tokenizer = load_tokenizer(config)
        assert started.wait(5)
    finally:
        release.set()
    assert tokenizer.native_bpe is None
    assert tokenizer.eos_token_id == tokenizer.backend_tokenizer.token_to_id("<|end|>")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
