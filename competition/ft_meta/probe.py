"""Check Glimmer's real tokenizer and Halo completion-only collator before training."""

from pathlib import Path

from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from competition.ft_meta.evaluate import MODEL, REVISION, TEMPLATE
from competition.ft_meta.overlap import load_frozen
from halo.data.collators.factory import select_data_collator


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    tokenizer.chat_template = TEMPLATE.read_text()
    config = AutoConfig.from_pretrained(MODEL, revision=REVISION)
    generation = GenerationConfig.from_pretrained(MODEL, revision=REVISION)
    collator = select_data_collator(
        tokenizer,
        train_on_completions_only=True,
        assistant_message_template="<|start|>assistant",
        model_config=config,
        generation_config=generation,
    )
    sample = load_frozen(Path("competition/ft_meta/data"))["train"][0]
    messages = sample["messages"]
    prompt = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True, reasoning_effort="low"
    )
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, reasoning_effort="low")
    if not rendered.startswith(prompt) or "Reasoning strength: low." not in prompt:
        raise RuntimeError("Training and generation chat templates disagree")
    ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if ids[: len(prompt_ids)] != prompt_ids:
        raise RuntimeError("Assistant prompt tokenization is not a prefix of training tokens")
    labels = collator([{"input_ids": ids}])["labels"][0].tolist()
    decoded = tokenizer.decode([label for label in labels if label != -100])
    prefix_length = len(prompt_ids) - len(collator.response_token_ids)
    if any(label != -100 for label in labels[:prefix_length]) or messages[-1]["content"] not in decoded:
        raise RuntimeError(f"Unexpected completion labels: {decoded!r}")
    print(f"FT_META_MASK_OK prompt_tokens={len(prompt_ids)} supervised_tokens={sum(x != -100 for x in labels)}")  # noqa: T201


if __name__ == "__main__":
    main()
