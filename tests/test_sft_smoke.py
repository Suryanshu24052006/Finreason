import json

import pytest

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"


def test_build_sft_dataset_prompt_completion(sample_examples):
    pytest.importorskip("datasets")
    from finreason.sft import build_sft_dataset

    ds = build_sft_dataset(sample_examples, lambda t: len(t.split()), budget=1792)
    assert len(ds) == 3
    row = ds[0]
    assert [m["role"] for m in row["prompt"]] == ["system", "user"]
    assert row["completion"] == [
        {"role": "assistant", "content": "Program: subtract(5829, 5735), divide(#0, 5735)"}
    ]


@pytest.mark.slow
def test_sft_smoke(sample_examples, tmp_path):
    pytest.importorskip("trl")
    from finreason.sft import train_sft

    cfg = {
        "name": "smoke",
        "model": TINY,
        "lora_r": 4,
        "lora_alpha": 8,
        "lora_dropout": 0.0,
        "target_modules": "all-linear",
        "load_4bit": False,
        "lr": 1e-3,
        "scheduler": "constant",
        "warmup_ratio": 0.0,
        "epochs": 1,
        "max_steps": 2,
        "per_device_batch": 1,
        "grad_accum": 1,
        "max_length": 512,
        "gradient_checkpointing": False,
        "seed": 42,
    }
    adapter = train_sft(cfg, train_examples=sample_examples, runs_dir=tmp_path)
    assert (adapter / "adapter_config.json").exists()
    losses = [json.loads(line) for line in (tmp_path / "smoke" / "metrics.jsonl").read_text().splitlines()]
    assert len([r for r in losses if "loss" in r]) == 2
    assert (tmp_path / "smoke" / "config.yaml").exists()


@pytest.mark.slow
def test_grpo_smoke(sample_examples, tmp_path):
    pytest.importorskip("trl")
    from finreason.grpo import train_grpo
    from finreason.sft import train_sft

    sft_cfg = {
        "name": "sft", "model": TINY, "lora_r": 4, "lora_alpha": 8, "lora_dropout": 0.0,
        "target_modules": "all-linear", "load_4bit": False, "lr": 1e-3, "scheduler": "constant",
        "warmup_ratio": 0.0, "epochs": 1, "max_steps": 1, "per_device_batch": 1, "grad_accum": 1,
        "max_length": 512, "gradient_checkpointing": False, "seed": 42,
    }
    adapter = train_sft(sft_cfg, train_examples=sample_examples, runs_dir=tmp_path)
    grpo_cfg = {
        "name": "grpo", "model": TINY, "num_generations": 2, "max_completion_length": 16,
        "beta": 0.04, "lr": 1e-5, "temperature": 0.9, "per_device_batch": 2, "grad_accum": 1,
        "max_steps": 2, "load_4bit": False, "seed": 42,
    }
    out = train_grpo(grpo_cfg, adapter, train_examples=sample_examples, runs_dir=tmp_path)
    assert (out / "adapter_config.json").exists()
    assert (tmp_path / "grpo" / "rollouts.jsonl").read_text().strip()


@pytest.mark.slow
def test_grpo_resume_keeps_logs(sample_examples, tmp_path):
    pytest.importorskip("trl")
    from finreason.grpo import train_grpo
    from finreason.sft import train_sft

    sft_cfg = {
        "name": "sft", "model": TINY, "lora_r": 4, "lora_alpha": 8, "lora_dropout": 0.0,
        "target_modules": "all-linear", "load_4bit": False, "lr": 1e-3, "scheduler": "constant",
        "warmup_ratio": 0.0, "epochs": 1, "max_steps": 1, "per_device_batch": 1, "grad_accum": 1,
        "max_length": 512, "gradient_checkpointing": False, "seed": 42,
    }
    adapter = train_sft(sft_cfg, train_examples=sample_examples, runs_dir=tmp_path)
    cfg = {
        "name": "grpo", "model": TINY, "num_generations": 2, "max_completion_length": 16,
        "beta": 0.04, "lr": 1e-5, "temperature": 0.9, "per_device_batch": 2, "grad_accum": 1,
        "max_steps": 2, "save_steps": 1, "load_4bit": False, "seed": 42,
    }
    train_grpo(cfg, adapter, train_examples=sample_examples, runs_dir=tmp_path)
    calls_before = len((tmp_path / "grpo" / "rollouts.jsonl").read_text().splitlines())
    train_grpo({**cfg, "max_steps": 3}, adapter, train_examples=sample_examples, runs_dir=tmp_path,
               resume=True)
    lines = (tmp_path / "grpo" / "rollouts.jsonl").read_text().splitlines()
    assert len(lines) > calls_before  # earlier rows kept, new rows appended
    assert len(lines) < 2 * calls_before + 2  # resumed from the step-2 checkpoint, not from scratch
