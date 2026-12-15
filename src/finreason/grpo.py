"""GRPO with an execution reward, starting from the SFT adapter (TRL GRPOTrainer)."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from finreason.data import Example, load_split, train_val_split
from finreason.evaluate import user_budget
from finreason.prompts import SYSTEM_PROMPT, build_context
from finreason.reward import INVALID, reward

SAMPLE_EVERY = 50


def make_reward_fn(by_id: dict[str, Example], rollouts_path: Path, num_generations: int = 4):
    """A TRL reward function that also logs reward stats and, every 50 calls, raw samples.

    `zero_variance_groups` is the share of questions whose sampled answers all got the same
    reward: GRPO's group-relative advantage is zero for them, so they teach the model nothing.
    TRL passes the samples for one question next to each other."""
    calls = {"n": 0}

    def execution_reward(prompts, completions, example_id, **kwargs) -> list[float]:
        calls["n"] += 1
        texts = [c[-1]["content"] if isinstance(c, list) else c for c in completions]
        exs = [by_id[i] for i in example_id]
        scores = [reward(t, ex) for t, ex in zip(texts, exs)]
        groups = [scores[i:i + num_generations] for i in range(0, len(scores), num_generations)]
        record: dict = {
            "call": calls["n"],
            "zero_variance_groups": sum(len(set(g)) == 1 for g in groups) / len(groups),
            "mean_reward": sum(scores) / len(scores),
            "invalid_rate": sum(s == INVALID for s in scores) / len(scores),
        }
        if calls["n"] % SAMPLE_EVERY == 1:
            record["samples"] = [
                {"call": calls["n"], "question": ex.question, "output": t, "reward": s,
                 "gold_program": ex.program}
                for t, ex, s in zip(texts, exs, scores)
            ]
        with rollouts_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        return scores

    return execution_reward


def train_grpo(
    cfg: dict,
    sft_adapter: Path,
    train_examples: list[Example] | None = None,
    runs_dir: Path = Path("runs"),
    data_dir: Path = Path("data/finqa"),
    resume: bool = False,
) -> Path:
    """Train from the SFT adapter. With resume=True, continue from the last checkpoint in
    runs/<name>/trainer (saved every `save_steps`) and keep the existing logs."""
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        TrainerCallback,
    )
    from trl import GRPOConfig, GRPOTrainer

    run_dir = runs_dir / cfg["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    if train_examples is None:
        train, _ = train_val_split(load_split(data_dir / "train.json"))
    else:
        train = train_examples
    by_id = {ex.id: ex for ex in train}

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
    tokenizer.padding_side = "left"

    def count(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    budget = user_budget(count, [])
    dataset = Dataset.from_list(
        [
            {
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_context(ex, count, budget).text},
                ],
                "example_id": ex.id,
            }
            for ex in train
        ]
    )

    use_cuda = torch.cuda.is_available()
    bf16 = use_cuda and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else (torch.float16 if use_cuda else torch.float32)
    kwargs: dict = {"dtype": dtype, "use_kernels": False}
    if cfg["load_4bit"]:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype
        )
        kwargs["device_map"] = "auto"
    base = AutoModelForCausalLM.from_pretrained(cfg["model"], **kwargs)
    model = PeftModel.from_pretrained(base, str(sft_adapter), is_trainable=True)

    metrics_path = run_dir / "metrics.jsonl"
    rollouts_path = run_dir / "rollouts.jsonl"
    checkpoints = sorted((run_dir / "trainer").glob("checkpoint-*"))
    resume = resume and bool(checkpoints)
    if not resume:
        for path in (metrics_path, rollouts_path):
            path.write_text("", encoding="utf-8")

    class JsonlLogger(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            if logs:
                with metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"step": state.global_step, **logs}) + "\n")

    args = GRPOConfig(
        output_dir=str(run_dir / "trainer"),
        num_generations=cfg["num_generations"],
        max_completion_length=cfg["max_completion_length"],
        beta=cfg["beta"],
        learning_rate=cfg["lr"],
        temperature=cfg["temperature"],
        per_device_train_batch_size=cfg["per_device_batch"],
        gradient_accumulation_steps=cfg["grad_accum"],
        max_steps=cfg["max_steps"],
        logging_steps=5,
        save_steps=cfg.get("save_steps", 100),
        bf16=bf16,
        fp16=use_cuda and not bf16,  # T4 and other pre-Ampere GPUs have no bf16
        gradient_checkpointing=True,
        seed=cfg["seed"],
        report_to="none",
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[make_reward_fn(by_id, rollouts_path, cfg["num_generations"])],
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        callbacks=[JsonlLogger()],
    )
    trainer.train(resume_from_checkpoint=resume or None)
    adapter_dir = run_dir / "adapter"
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    return adapter_dir
