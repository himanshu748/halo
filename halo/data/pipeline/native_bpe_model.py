"""Validate and prepare a serialized BPE model without loading the tokenizer runtime."""

import json
import marshal
import sys
from array import array
from pathlib import Path

_ABSENT = (1 << 32) - 1


def _model_options(state):
    model = state["model"]
    post = state["post_processor"]
    normalizer = state["normalizer"] or {}
    split = state["pre_tokenizer"] or {}
    delimiter = normalizer.get("pattern", {}).get("String")
    replacement = normalizer.get("content")
    if (
        model.get("type") != "BPE"
        or model.get("dropout") is not None
        or model.get("ignore_merges")
        or model.get("continuing_subword_prefix")
        or model.get("end_of_word_suffix")
        or state["truncation"]
        or state["padding"]
        or (
            post is not None
            and (
                post.get("type") != "TemplateProcessing"
                or post.get("single") != [{"Sequence": {"id": "A", "type_id": 0}}]
            )
        )
        or normalizer.get("type") != "Replace"
        or not delimiter
        or not isinstance(replacement, str)
        or not replacement
        or "\0" in delimiter + replacement
        or (
            split
            and split
            != {"type": "Split", "pattern": {"String": delimiter}, "behavior": "MergedWithPrevious", "invert": False}
        )
        or len(delimiter) != 1
        or delimiter in replacement
    ):
        return None
    return delimiter, replacement


def model_data(model, added_tokens, delimiter, replacement):
    vocab = model["vocab"]
    unk = vocab.get(model.get("unk_token"))
    if unk is None or len(set(vocab.values())) != len(vocab) or any(not 0 <= i < (1 << 31) for i in vocab.values()):
        return None
    symbols = [(token, idx) for token, idx in vocab.items() if len(token) == 1]
    for token in added_tokens:
        content, idx = token["content"], token["id"]
        if (
            not content
            or not 0 <= idx < (1 << 31)
            or any(token[k] for k in ("single_word", "lstrip", "rstrip", "normalized"))
        ):
            return None
        symbols.append((content, idx))
    rules = array("I")
    blocked = set()
    can_split = len(replacement) == 1 and replacement in vocab
    fallback_symbols = {f"<0x{i:02X}>" for i in range(256)} if model["byte_fallback"] else set()
    fallback_symbols.add(model.get("unk_token"))
    for left, right in model["merges"]:
        merged = left + right
        try:
            rules.extend((vocab[left], vocab[right], vocab[merged]))
        except KeyError:
            return None
        if left in fallback_symbols or right in fallback_symbols or merged in fallback_symbols:
            can_split = False
        if can_split:
            index = merged.find(replacement, 1)
            while index >= 0:
                blocked.add(merged[index - 1])
                index = merged.find(replacement, index + 1)
    byte_ids = [vocab.get(f"<0x{i:02X}>", _ABSENT) for i in range(256)] if model["byte_fallback"] else [_ABSENT] * 256
    if model["byte_fallback"] and _ABSENT in byte_ids:
        return None
    # The first merge crossing a split would produce a surface containing its adjacent pair.
    safe = bytes(i for i in range(1, 128) if can_split and chr(i) not in blocked and chr(i) != replacement)
    tokens, ids = zip(*symbols, strict=True) if symbols else ((), ())
    return (
        tokens,
        ids,
        rules.tobytes(),
        byte_ids,
        unk,
        model["fuse_unk"],
        delimiter,
        replacement,
        len(added_tokens),
        safe,
    )


def parse_model(serialized):
    try:
        state = json.loads(serialized)
    except (ValueError, TypeError):
        return None
    if options := _model_options(state):
        return state["model"], state["added_tokens"], *options
    return None


if __name__ == "__main__":
    snapshot, result = map(Path, sys.argv[1:])
    model = parse_model(snapshot.read_bytes())
    with result.open("wb") as output:
        marshal.dump(model_data(*model) if model is not None else None, output)
