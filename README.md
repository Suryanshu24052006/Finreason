# FinReason: a 1.7B model trained to answer numeric questions on financial reports

![tests](https://github.com/Suryanshu24052006/finreason/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
[![model](https://img.shields.io/badge/%F0%9F%A4%97%20model-finreason--1.7b--gguf-yellow)](https://huggingface.co/Suryanshu1000/finreason-1.7b-gguf)
[![examples](https://img.shields.io/badge/worked-examples-2b6cb0)](https://huggingface.co/spaces/Suryanshu1000/finreason)
![license](https://img.shields.io/badge/license-MIT-green)

**Worked examples:** https://huggingface.co/spaces/Suryanshu1000/finreason (real test questions, each system's actual program). **Model:** [Suryanshu1000/finreason-1.7b-gguf](https://huggingface.co/Suryanshu1000/finreason-1.7b-gguf) (Q8_0 GGUF, 1.8 GB, plus the LoRA adapter). Run the demo locally: `pip install -r app/requirements.txt && python app/app.py`.

**In 30 seconds**
- Fine-tunes a 1.7B open model (Qwen3-1.7B, QLoRA) on FinQA, 8,281 expert-written questions over
  S&P 500 earnings reports, with a **GRPO** stage (the reinforcement-learning method behind
  DeepSeek-R1) whose reward checks whether the answer is right.
- The model writes a small calculation program (`subtract(5829, 5735), divide(#0, 5735)`); a
  whitelisted interpreter runs it. The model picks the numbers and steps, Python does the
  arithmetic, and every answer shows its working. The interpreter reproduces the gold answer for
  **all 8,281** FinQA programs.
- Compares systems on the same questions with paired significance tests (McNemar and bootstrap
  CIs): the base model zero- and 3-shot, fine-tuned (SFT), and fine-tuned + RL (GRPO).
- Exports the model as an 8-bit GGUF (published on Hugging Face) that runs on a CPU with llama.cpp.
  Serving code: a FastAPI service (Docker, request logging, metrics page) and a Gradio app.
- 110+ pytest cases (including 4 small end-to-end training runs), CI on every push.

A company that wants an assistant for analysts can call a large hosted model for every question,
or host a small model itself. FinReason measures the second option: **how far does a 1.7B model
get when it is trained on one 6 GB laptop GPU (RTX 4050, about 2 hours of SFT) and hosted on a CPU?**

## Results

Every number below is copied from `results/` by `scripts/update_readme.py`; nothing is typed by hand.
Each system is scored once on the test split; choices are made on validation only.

<!-- results:start -->
### Accuracy on the FinQA test split

| system | accuracy (95% CI) | lenient | valid program | table / text / both | 1 / 2 / 3+ steps | n |
| --- | --- | --- | --- | --- | --- | --- |
| base-zero | 11.2% (9.3%–13.0%) | 11.9% | 73.4% | 12.0% / 9.5% / 10.1% | 17.1% / 3.9% / 0.0% | 1147 |
| base-few | 29.1% (26.5%–31.7%) | 31.3% | 87.4% | 34.6% / 18.0% / 24.7% | 44.5% / 10.3% / 1.2% | 1147 |
| sft | 65.0% (62.2%–67.7%) | 66.8% | 99.7% | 69.7% / 62.5% / 48.7% | 71.1% / 61.6% / 34.5% | 1147 |
| grpo | 65.4% (62.6%–68.1%) | 67.1% | 99.7% | 69.8% / 63.6% / 48.7% | 70.9% / 62.1% / 38.1% | 1147 |

Accuracy on trimmed pages (context over the token budget) vs the rest:

- base-zero: trimmed pages 4.8% of 62; other pages 11.5% of 1085
- base-few: trimmed pages 26.4% of 610; other pages 32.2% of 537
- sft: trimmed pages 53.2% of 62; other pages 65.7% of 1085
- grpo: trimmed pages 51.6% of 62; other pages 66.2% of 1085

Paired comparisons (same questions):

- sft vs base-zero: +53.9 points (95% CI +50.8 to +56.9), McNemar p = 1.74e-163, n = 1147
- sft vs base-few: +35.9 points (95% CI +32.8 to +38.9), McNemar p = 6.97e-94, n = 1147
- grpo vs sft: +0.3 points (95% CI -0.3 to +1.0), McNemar p = 0.388, n = 1147
<!-- results:end -->

<!-- preliminary:start -->
### Choosing the base model (validation split, 300 questions, greedy decoding)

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

<!-- inference:start -->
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
4. **SFT.** QLoRA (4-bit NF4, LoRA r=16 on all linear layers), loss on the program only; 200 steps of
   16 examples (about 0.57 epoch: the loss stopped falling after about 100 steps).
5. **GRPO.** Starts from the SFT adapter; 4 samples per question, 2 questions per step, 120 steps; reward 1.0 for a correct answer,
   0.1 for a valid program with the wrong answer, 0 otherwise; no KL penalty (beta = 0, as in DAPO and
   Dr. GRPO): with LoRA on top of the SFT adapter, a KL term would pull towards the base model, not SFT.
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
python scripts/train_sft.py --config configs/sft_laptop.yaml      # the reported run: 200 steps, 6 GB GPU
python scripts/train_grpo.py --config configs/grpo_laptop.yaml --sft-adapter runs/sft-r16-s200/adapter
# larger GPU: configs/sft.yaml and configs/grpo.yaml, or notebooks/grpo_kaggle.ipynb on Kaggle/Colab
python scripts/run_eval.py --system sft --adapter runs/sft-r16-s200/adapter --split test --yes
python scripts/summarize_results.py --split test
```

Quantization and the cost table: `docs/quantize.md`. API: `uvicorn api.main:create_app_from_env --factory`
with `FINREASON_GGUF` set, or `docker build -t finreason .`.

## Limitations

- FinQA has been public since 2021, so large hosted models may have seen it during training. Base vs
  trained comparisons use the same model and the same questions, so they stay fair.
- About 5% of pages are trimmed to fit the context budget; accuracy on those is reported separately.
- Execution accuracy can count a wrong program as right when it happens to give the same number.
- One small model, one dataset, one seed: the gains are measured, not guaranteed elsewhere.

## Project layout

`src/finreason/` data, program, prompts, metrics, stats, generate, evaluate, sft, reward, grpo,
rollouts, export, bench, report · `scripts/` one command per stage · `api/` FastAPI service ·
`app/` Hugging Face Space · `notebooks/` GRPO on Kaggle/Colab · `results/` every reported number.
