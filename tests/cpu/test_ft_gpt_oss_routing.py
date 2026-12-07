import json
from collections import Counter

import pytest
import torch
import yaml
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from competition.ft_gpt_oss.data import (
    ROUTES,
    SEED,
    build_bundle,
    validate_teacher_frames,
    verify_disjoint,
    write_bundle,
)
from competition.ft_gpt_oss.evaluate import SEEDS, _load_suite, evaluate, extract_response, score_response
from competition.ft_gpt_oss.train import write_training_config


def test_bundle_is_deterministic_balanced_and_disjoint(tmp_path):
    first = write_bundle(tmp_path / "first")
    assert first == write_bundle(tmp_path / "second")
    assert first["max_cross_split_trigram_jaccard"] < 0.75
    assert first["openrouter_train_rows"] == 305
    splits = build_bundle()
    for split, count in (("train", 48), ("test", 8)):
        rows = splits[split]
        assert Counter((row["answer"]["queue"], row["answer"]["priority"]) for row in rows) == {
            (route, priority): count for route in ROUTES for priority in ("urgent", "normal")
        }
        assert (tmp_path / "first" / f"{split}.jsonl").read_bytes() == (
            tmp_path / "second" / f"{split}.jsonl"
        ).read_bytes()
    with pytest.raises(ValueError, match="both splits"):
        verify_disjoint(splits["train"], [splits["train"][0]])
    with pytest.raises(ValueError, match="Near duplicate"):
        verify_disjoint(
            [
                {
                    "family": "first",
                    "ticket": "the second report generation service says processing was suspended today",
                }
            ],
            [
                {
                    "family": "second",
                    "ticket": "the second report generation service says processing was suspended yesterday",
                }
            ],
        )


def test_exact_schema_and_harmony_final():
    answer = {"queue": "access", "priority": "normal"}
    assert score_response('{"priority":"normal", "queue":"access"}', answer)
    assert not score_response('{"queue":"access","queue":"access","priority":"normal"}', answer)
    assert not score_response('{"queue":"access","priority":"normal","explanation":""}', answer)
    assert not score_response('```json\n{"queue":"access","priority":"normal"}\n```', answer)
    assert score_response(" Tokyo. ", "Tokyo")
    assert not score_response("Tokyo is the answer", "Tokyo")
    tokenizer = type("Tokenizer", (), {"all_special_tokens": ["<|return|>"]})()
    assert extract_response("<|channel|>analysis<|message|>thinking", tokenizer) == ""
    assert (
        extract_response("<|channel|>analysis<|message|>thinking<|channel|>final<|message|>{}<|return|>", tokenizer)
        == "{}"
    )


@pytest.mark.parametrize(
    ("response", "correct"),
    [
        ("Twenty-one.", True),
        (" 21 weeks. ", True),
        ("Twenty one weeks", True),
        ("21 days.", False),
        ("20 weeks.", False),
        ("Not 21 weeks.", False),
        ("21 weeks or 22 weeks.", False),
    ],
)
def test_concise_numeric_answers(response, correct):
    assert score_response(response, "21", "How many weeks are left?") is correct


def test_fresh_general_suite_can_run_independently(tmp_path):
    splits = build_bundle()
    rows = splits["regression"]
    assert len(rows) == len({row["id"] for row in rows}) == len({row["prompt"] for row in rows}) == 24
    assert {row["prompt"] for row in rows}.isdisjoint(row["messages"][0]["content"] for row in splits["train"])
    (tmp_path / "regression.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert _load_suite(tmp_path, None, ("regression",)) == {"regression": rows}


def test_teacher_frames_cannot_change_rule_slots():
    with pytest.raises(ValueError, match="each rule source slot"):
        validate_teacher_frames(["{site}: {issue}. {context}."])
    with pytest.raises(ValueError, match="each rule source slot"):
        validate_teacher_frames(["{site}: {issue!r}. {impact}. {context}."])


def test_dataset_override_is_written_to_halo_recipe(tmp_path):
    data = tmp_path / "data"
    write_bundle(data)
    checkpoint_dir = tmp_path / "checkpoints"
    config = yaml.safe_load(write_training_config(data, checkpoint_dir).read_text())
    assert config["dataset"] == str(data / "train.jsonl")
    assert config["output_dir"] == str(checkpoint_dir)
    assert config["seed"] == SEED


def test_tiny_model_cpu_train_save_reload_and_matched_eval(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    data_dir = tmp_path / "data"
    write_bundle(data_dir)
    rows = [json.loads(line) for line in (data_dir / "train.jsonl").read_text().splitlines()]
    splitter = Whitespace()
    words = sorted(
        {word for row in rows[:4] for msg in row["messages"] for word, _ in splitter.pre_tokenize_str(msg["content"])}
    )
    vocab = {word: idx for idx, word in enumerate(["<pad>", "<eos>", "<unk>", *words])}
    raw_tokenizer = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    raw_tokenizer.pre_tokenizer = splitter
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw_tokenizer,
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
        chat_template="{% for msg in messages %}{{ msg.content + ' ' }}{% endfor %}",
    )
    torch.manual_seed(SEED)
    base_dir = tmp_path / "base"
    model = GPT2LMHeadModel(
        GPT2Config(vocab_size=len(vocab), n_embd=16, n_layer=1, n_head=1, n_positions=256, eos_token_id=1)
    )
    model.save_pretrained(base_dir)
    tokenizer.save_pretrained(base_dir)
    trained = get_peft_model(
        model, LoraConfig(r=2, lora_alpha=4, target_modules=["c_attn"], fan_in_fan_out=True, task_type="CAUSAL_LM")
    )
    optimizer = torch.optim.AdamW(trained.parameters(), lr=0.01)
    ids = tokenizer.apply_chat_template(rows[0]["messages"], tokenize=True, return_dict=True, return_tensors="pt")[
        "input_ids"
    ]
    loss = trained(input_ids=ids, labels=ids).loss
    assert torch.isfinite(loss)
    loss.backward()
    optimizer.step()
    assert any(param.count_nonzero() for name, param in trained.named_parameters() if "lora_B" in name)
    adapter_path = tmp_path / "adapter"
    trained.save_pretrained(adapter_path)

    report = evaluate(str(base_dir), None, str(adapter_path), True, data_dir, SEEDS, 2, 2, limit=2)
    assert set(report) == {"base", "trained"}
    for arm in report.values():
        assert set(arm["seeds"]) == {str(seed) for seed in SEEDS}
        for result in arm["seeds"].values():
            assert [p["id"] for p in result["test"]["predictions"]] == [
                json.loads(row)["id"] for row in (data_dir / "test.jsonl").read_text().splitlines()[:2]
            ]
            assert len(result["regression"]["predictions"]) == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
