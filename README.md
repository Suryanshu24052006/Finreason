# FinReason: a 1.7B model trained to answer numeric questions on financial reports

![tests](https://github.com/Suryanshu24052006/finreason/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**In 30 seconds**
- Fine-tunes a 1.7B open model (Qwen3-1.7B, QLoRA) on FinQA, 8,281 expert-written questions over
  S&P 500 earnings reports, then trains it further with **GRPO**, the reinforcement-learning method
  behind DeepSeek-R1, using a reward that checks whether the answer is right.
- The model writes a small calculation program (`subtract(5829, 5735), divide(#0, 5735)`); a
  whitelisted interpreter runs it. The model picks the numbers and steps, Python does the
  arithmetic, and every answer shows its working. The interpreter reproduces the gold answer for
  **all 8,281** FinQA programs.
- Built to compare the base model (zero- and 3-shot), fine-tuned, fine-tuned + RL, and a 70B hosted
  model on the same questions, with paired significance tests (McNemar and bootstrap CIs).
- Quantizes to 8-bit and 4-bit GGUF and measures accuracy, latency and cost per 1,000 questions.
  Serving code: a FastAPI service (Docker, request logging, metrics page) and a Gradio demo.
- 110+ pytest cases (including 4 small end-to-end training runs), CI on every push.

> **Status (Dec 2026):** pipeline, evaluation harness, API and demo are built and tested.
> Base model chosen on validation (below). Fine-tuning is running; test-set results, the RL step
> and the live demo are added as they finish. Nothing in this README is a projected number.

A company that wants an assistant for analysts can call a large hosted model for every question,
or host a small model itself. FinReason asks the question that decides it: **how close does a
1.7B model you train and host yourself get to a large API model on this task, and what does each
cost per question?**

## Results

Every number here is copied from `results/` by `scripts/update_readme.py`; nothing is typed by hand.
Systems: `base-zero` and `base-few` (Qwen3-1.7B, zero- and 3-shot), `sft` (fine-tuned),
`grpo` (fine-tuned + RL), `hosted` (a 70B model over an API). Systems not yet run say so.

### Accuracy on the FinQA test set (1,147 questions)

<!-- results:start -->
_Test-set runs in progress._
<!-- results:end -->

### Results so far: choosing the base model (validation split, 300 questions)

<!-- preliminary:start -->
| Model | Zero-shot accuracy | Zero-shot valid programs | 3-shot accuracy | 3-shot valid programs |
| --- | --- | --- | --- | --- |
| Qwen/Qwen2.5-1.5B-Instruct | 0.0% | 10.0% | 7.3% | 49.7% |
| Qwen/Qwen3-1.7B | 10.0% | 74.7% | 34.7% | 90.0% |

Chosen: **Qwen/Qwen3-1.7B** (Apache-2.0). Both models were scored on the same questions with the
same prompt; the choice uses validation data only. Zero-shot Qwen2.5 mostly nests operations and
quotes row names, which FinQA's program language does not allow, so 3-shot accuracy is also shown.
Files: results/val/cand-*.jsonl.

Note: these 300 questions come from an earlier validation split made by question id. The split is
now made by report page (no page shared with training). Both models here are untrained, so
shared pages cannot help either of them, and the comparison stands.
<!-- preliminary:end -->

### Inference: accuracy, speed and cost

<!-- inference:start -->
_Quantization and the cost benchmark follow the GRPO run (`docs/quantize.md`)._
<!-- inference:end -->

## How it works

1. **Data.** FinQA's official train/dev/test splits. 10% of train is held out, by whole report page
   (seed 42), for every choice: model, prompt, hyperparameters. The test split is scored once per final system.
2. **Interpreter** (`src/finreason/program.py`). Ten operations, `#n` references and constants, no
   `eval`. It reads numbers the way FinQA's own executor does (`6%` is 0.06, `(1,234)` is negative,
   duplicated cells like `22% ( 22 % )`) and reproduces the gold answer for 8,281 of 8,281 programs.
3. **Prompt.** Text before the table, the table as Markdown, text after, the question. About 5% of
   pages exceed the 1,792-token prompt budget; for those, sentences are trimmed from the outer ends
   first and the table is kept (`results/token_stats.md`).
4. **SFT.** QLoRA (4-bit NF4, LoRA r=16 on all linear layers), loss on the program only.
5. **GRPO.** Starts from the SFT adapter; 4 samples per question; reward 1.0 for a correct answer,
   0.1 for a valid program with the wrong answer, 0 otherwise; KL penalty to the SFT model.
   Samples are logged and checked for reward hacking, including how often all samples for a question
   get the same reward (no learning signal); the report is written to `results/reward_hacking.md`
   after the run.
6. **Scoring.** Execution accuracy: the program's result must match the gold answer within relative
   1e-3. A lenient score that forgives a x100 percent slip is reported next to it, never as the headline.

## Reproduce

```
pip install -e .[train,dev]
python scripts/download_data.py
python scripts/run_eval.py --system base-zero --split val          # also base-few
python scripts/train_sft.py --config configs/sft.yaml
# GRPO: notebooks/grpo_kaggle.ipynb on a free Kaggle/Colab GPU, or scripts/train_grpo.py
python scripts/run_eval.py --system sft --adapter runs/sft-r16/adapter --split test --yes
python scripts/summarize_results.py --split test
```

Quantization and the cost table: `docs/quantize.md`. API: `uvicorn api.main:create_app_from_env --factory`
with `FINREASON_GGUF` set, or `docker build -t finreason .`.

## Limitations

- FinQA has been public since 2021, so large hosted models may have seen it during training. Base vs
  trained comparisons use the same model and stay fair; hosted-model numbers may be inflated.
- About 5% of pages are trimmed to fit the context budget; accuracy on those is reported separately.
- Execution accuracy can count a wrong program as right when it happens to give the same number.
- One small model, one dataset, one seed: the gains are measured, not guaranteed elsewhere.

## Project layout

`src/finreason/` data, program, prompts, metrics, stats, generate, evaluate, sft, reward, grpo,
rollouts, export, bench, report · `scripts/` one command per stage · `api/` FastAPI service ·
`app/` Hugging Face Space · `notebooks/` GRPO on Kaggle/Colab · `results/` every reported number.
