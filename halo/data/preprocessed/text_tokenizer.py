"""Lazy Hugging Face tokenizer for an offline Arrow text bake."""

from collections.abc import Callable
from concurrent.futures import Future

from transformers import PreTrainedTokenizer

from halo.data.pipeline.bpe_engine import ByteLevelBpe


def _restored_tokenizer(tokenizer: PreTrainedTokenizer) -> PreTrainedTokenizer:
    return tokenizer


class LocalTextTokenizer:
    """Keep native BPE until callers need the full tokenizer interface."""

    def __init__(
        self,
        pending: Future[tuple[ByteLevelBpe, dict] | None],
        load_hf: Callable[[], PreTrainedTokenizer],
        name: str,
        template,
    ):
        object.__setattr__(self, "_pending", pending)
        object.__setattr__(self, "_load_hf", load_hf)
        object.__setattr__(self, "_hf", None)
        object.__setattr__(self, "_local_metadata", {"name_or_path": name, "chat_template": template})

    @property
    def native_bpe(self) -> ByteLevelBpe | None:
        """Disable native encoding once the public HF backend can have been mutated."""
        native = self._pending.result() if self._hf is None else None
        return native[0] if native is not None else None

    @property
    def __class__(self) -> type:
        return type(self._tokenizer())

    def __getattr__(self, name):
        if self._hf is None:
            native = self._pending.result()
            if native is not None:
                if name == "vocab_size":
                    return native[0].vocab_size
                if name in self._local_metadata:
                    return self._local_metadata[name]
                if name in native[1]:
                    return native[1][name]
        return getattr(self._tokenizer(), name)

    def __setattr__(self, name, value):
        setattr(self._tokenizer(), name, value)

    def __call__(self, *args, **kwargs):
        return self._tokenizer()(*args, **kwargs)

    def __len__(self):
        engine = self.native_bpe
        return engine.length if engine is not None else len(self._tokenizer())

    def __reduce__(self):
        return _restored_tokenizer, (self._tokenizer(),)

    def _tokenizer(self) -> PreTrainedTokenizer:
        if self._hf is None:
            self._pending.result()
            object.__setattr__(self, "_hf", self._load_hf())
        return self._hf
