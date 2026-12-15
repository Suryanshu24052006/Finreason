"""QLoRA supervised fine-tuning: the model learns to write the gold FinQA program."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path

import yaml

from finreason.data import Example, load_split, train_val_split
from finreason.evaluate import user_budget
from finreason.prompts import SYSTEM_PROMPT, build_context, target_text


def build_sft_dataset(examples: list[Example], count_tokens: Callable[[str], int], budget: int):
    """Prompt/completion rows, so the loss falls on the answer only (TRL's default for this format)."""
    from datasets import Dataset

    rows = [
        {
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_context(ex, count_tokens, budget).text},
            ],
            "completion": [{"role": "assistant", "content": target_text(ex)}],
        }
        for ex in examples
    ]
    return Dataset.from_list(rows)


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def train_sft(
    cfg: dict,
    train_examples: list[Example] | None = None,
    runs_dir: Path = Path("runs"),
    data_dir: Path = Path("data/finqa"),
) -> Path:
    """Train a LoRA adapter and return its directory (runs/<name>/adapter)."""
    import torch
    from peft import LoraConfig
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        TrainerCallback,
    )
    from trl import SFTConfig, SFTTrainer

    run_dir = runs_dir / cfg["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (run_dir / "git_commit.txt").write_text(_git_commit() + "\n", encoding="utf-8")

    if train_examples is None:
        train_examples, _ = train_val_split(load_split(data_dir / "train.json"))

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"])

    def count(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    dataset = build_sft_dataset(train_examples, count, user_budget(count, []))

    use_cuda = torch.cuda.is_available()
    bf16 = use_cuda and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else (torch.float16 if use_cuda else torch.float32)
    model_kwargs: dict = {"dtype": dtype, "use_kernels": False}
    if cfg["load_4bit"]:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype
        )
        model_kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], **model_kwargs)

    metrics_path = run_dir / "metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")

    class JsonlLogger(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs:
                with metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"step": state.global_step, **logs}) + "\n")

    report_to = "none"
    try:
        import mlflow  # noqa: F401

        report_to = "mlflow"
    except ImportError:
        pass

    args = SFTConfig(
        output_dir=str(run_dir / "trainer"),
        num_train_epochs=cfg["epochs"],
        max_steps=cfg.get("max_steps", -1),
        per_device_train_batch_size=cfg["per_device_batch"],
        gradient_accumulation_steps=cfg["grad_accum"],
        learning_rate=cfg["lr"],
        lr_scheduler_type=cfg["scheduler"],
        warmup_steps=cfg["warmup_ratio"],  # a float in [0, 1) is a ratio in transformers 5
        logging_steps=1 if cfg.get("max_steps", -1) > 0 else 10,
        save_strategy="no",
        bf16=bf16,
        fp16=use_cuda and not bf16,
        gradient_checkpointing=cfg["gradient_checkpointing"],
        max_length=cfg["max_length"],
        seed=cfg["seed"],
        report_to=report_to,
    )
    peft_config = LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        target_modules=cfg["target_modules"],
        task_type="CAUSAL_LM",
    )
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=[JsonlLogger()],
    )
    trainer.train()
    adapter_dir = run_dir / "adapter"
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    return adapter_dir
