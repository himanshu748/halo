"""The source-built encoder preserves merge order and fallback token IDs."""

import shutil
from pathlib import Path

import pyarrow as pa
import pytest
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers

from halo.data.pipeline import native_bpe
from halo.data.pipeline.native_bpe import native_bpe_library


@pytest.mark.skipif(shutil.which("g++") is None, reason="native BPE requires g++")
def test_native_bpe_uses_prestarted_compile_and_removes_it(monkeypatch):
    class Owner:
        pass

    owner = Owner()
    backend = Tokenizer(models.BPE({"x": 0, "▁": 1}, [], unk_token="x"))
    backend.normalizer = normalizers.Replace(" ", "▁")
    build = native_bpe.start_native_bpe_build()
    native_bpe.stage_native_bpe_build(owner, build)
    monkeypatch.setattr(native_bpe, "start_native_bpe_build", lambda: pytest.fail("started a second compile"))

    with native_bpe_library(backend, tokenizer=owner) as library:
        assert library is not None
        assert build.process.poll() == 0
        assert Path(library.library).is_file()
    assert not Path(build.library).exists()


@pytest.mark.skipif(shutil.which("g++") is None, reason="native BPE requires g++")
@pytest.mark.parametrize("replacement", ["▁", "!"])
def test_native_bpe_prepares_only_the_current_snapshot(monkeypatch, replacement):
    class Owner:
        pass

    owner = Owner()
    backend = Tokenizer(models.BPE({"x": 0, "▁": 1, "!": 2}, [], unk_token="x"))
    backend.normalizer = normalizers.Replace(" ", "▁")
    build = native_bpe.start_native_bpe_build()
    native_bpe.stage_native_bpe_build(owner, build, backend=backend)
    if replacement == "▁":
        monkeypatch.setattr(native_bpe, "model_data", lambda *args: pytest.fail("rebuilt matching tables in parent"))
    else:
        backend.normalizer = normalizers.Replace(" ", replacement)

    with native_bpe_library(backend, tokenizer=owner) as library:
        assert library is not None
        assert build.process.poll() == 0
        assert build.preparation[2].poll() == 0
        _, values = library.load().encode(pa.array(["x x"]), 10, -1)
        assert values.to_pylist() == backend.encode("x x").ids
    assert not Path(build.directory.name).exists()


@pytest.mark.skipif(shutil.which("g++") is None, reason="native BPE requires g++")
@pytest.mark.parametrize("inert_split", [False, True])
def test_native_bpe_keeps_crossing_merges(inert_split):
    words = ["<unk>", "a", ">", "▁", "▁a", ">▁", *[f"<0x{i:02X}>" for i in range(256)]]
    vocab = dict(zip(words, range(len(words)), strict=True))
    tokenizer = Tokenizer(
        models.BPE(vocab, [(">", "▁"), ("▁", "a")], unk_token="<unk>", fuse_unk=True, byte_fallback=True)
    )
    tokenizer.normalizer = normalizers.Replace(" ", "▁")
    if inert_split:
        tokenizer.pre_tokenizer = pre_tokenizers.Split(" ", behavior="merged_with_previous")
    tokenizer.add_special_tokens(["<TAG>"])
    raw = ["a a a", "> a", ">▁a", "a  a", "a 🧬", "a<TAG> a", " 🦊 a", None, ""]
    strings = pa.array(["outside", *raw]).slice(1)
    controls = [e.ids for e in tokenizer.encode_batch([s for s in raw if s], add_special_tokens=False)]
    with native_bpe_library(tokenizer) as library:
        assert library is not None
        encoder = library.load()
        full_lengths, full_values = encoder.encode(strings, 256, -1)
        cap_lengths, cap_values = encoder.encode(strings, 2, vocab["a"])
    for lengths, values, expected in (
        (full_lengths, full_values, controls),
        (cap_lengths, cap_values, [ids[:2] + [vocab["a"]] for ids in controls]),
    ):
        assert lengths.tolist() == [len(ids) for ids in expected]
        assert values.to_pylist() == [token for ids in expected for token in ids]


@pytest.mark.skipif(shutil.which("g++") is None, reason="native BPE requires g++")
def test_native_bpe_fuses_only_unknown_characters():
    tokenizer = Tokenizer(models.BPE({"x": 0, "▁": 1}, [], unk_token="x", fuse_unk=True))
    tokenizer.normalizer = normalizers.Replace(" ", "▁")
    texts = ["x?", "?x", "x??", "??x", "x¿? x", "xx"]
    expected = [encoding.ids for encoding in tokenizer.encode_batch(texts)]
    with native_bpe_library(tokenizer) as library:
        assert library is not None
        lengths, ids = library.load().encode(pa.array(texts), 256, -1)
    assert lengths.tolist() == [len(row) for row in expected]
    assert ids.to_pylist() == [token for row in expected for token in row]


@pytest.mark.skipif(shutil.which("g++") is None, reason="native BPE requires g++")
def test_native_bpe_reuses_chunks_without_reusing_prior_row_content():
    words = ["<unk>", "a", "b", "▁", "▁a", "▁b"]
    tokenizer = Tokenizer(
        models.BPE({word: idx for idx, word in enumerate(words)}, [("▁", "a"), ("▁", "b")], unk_token="<unk>")
    )
    tokenizer.normalizer = normalizers.Replace(" ", "▁")
    texts = ["a b " * 30, "b▁a", "a b", "a  a", "b a", "a"]
    with native_bpe_library(tokenizer) as library:
        assert library is not None
        encoder = library.load()
        for batch in (texts, texts[::-1]):
            expected = [e.ids for e in tokenizer.encode_batch(batch)]
            lengths, values = encoder.encode(pa.array(batch), 256, -1)
            assert lengths.tolist() == [len(ids) for ids in expected]
            assert values.to_pylist() == [token for ids in expected for token in ids]


def test_native_bpe_defers_unsupported_normalization():
    tokenizer = Tokenizer(models.BPE({"<unk>": 0}, [], unk_token="<unk>"))
    tokenizer.normalizer = normalizers.NFC()
    with native_bpe_library(tokenizer) as library:
        assert library is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
