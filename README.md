# FinReason: a 1.7B model trained to answer numeric questions on financial reports

![tests](https://github.com/Suryanshu24052006/finreason/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
[![model](https://img.shields.io/badge/%F0%9F%A4%97%20model-finreason--1.7b--gguf-yellow)](https://huggingface.co/Suryanshu1000/finreason-1.7b-gguf)
[![examples](https://img.shields.io/badge/worked-examples-2b6cb0)](https://huggingface.co/spaces/Suryanshu1000/finreason)
![license](https://img.shields.io/badge/license-MIT-green)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Suryanshu24052006/Finreason/blob/main/notebooks/try_finreason.ipynb)

[![FinReason worked-examples page](docs/img/showcase.png)](https://huggingface.co/spaces/Suryanshu1000/finreason)

**Qwen3-1.7B fine-tuned on one 6 GB laptop GPU: FinQA test accuracy 29.1% → 65.0%** (+35.9 points,
McNemar p ≈ 7e-94). The model writes a small calculation program; a whitelisted interpreter does the
arithmetic, so every answer shows its working.
[Worked examples](https://huggingface.co/spaces/Suryanshu1000/finreason) ·
[Model (GGUF + LoRA)](https://huggingface.co/Suryanshu1000/finreason-1.7b-gguf) ·
[Try it in Colab](https://colab.research.google.com/github/Suryanshu24052006/Finreason/blob/main/notebooks/try_finreason.ipynb) (free, no setup)

- **Data:** FinQA, 8,281 expert-written questions over S&P 500 annual reports; validation split by report page.
- **Training:** QLoRA SFT (about 2 h on an RTX 4050), then GRPO with an execution reward.
- **Evaluation:** paired McNemar tests and bootstrap CIs; the interpreter reproduces all 8,281 gold answers.
- **Serving:** 8-bit GGUF for CPU (llama.cpp), FastAPI service with Docker, Gradio app; 110+ tests, CI.

## Results

[![Accuracy of each system on the FinQA test split](docs/img/results.png)](https://huggingface.co/spaces/Suryanshu1000/finreason)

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

**How it compares** (other rows quoted from the papers; setups differ, so a rough guide, not a leaderboard):

| System | Parameters | Trained on FinQA? | Test accuracy | Source |
| --- | --- | --- | --- | --- |
| Human experts | - | - | 91.2% | [Chen et al., 2021](https://arxiv.org/abs/2109.00122) |
| GPT-4, chain of thought | undisclosed | no | 78.0% | [Li et al., 2023](https://arxiv.org/abs/2305.05862) |
| GPT-4, zero-shot | undisclosed | no | 68.8% | Li et al., 2023 |
| **FinReason SFT (this project)** | **1.7B** | **yes, 2 h on a laptop GPU** | **65.0%** | this repository |
| ChatGPT (GPT-3.5), chain of thought | undisclosed | no | 63.9% | Li et al., 2023 |
| FinQANet (RoBERTa-large), the original FinQA model | 0.36B + retriever | yes | 61.2% | Chen et al., 2021 |
| ChatGPT (GPT-3.5), 3-shot | undisclosed | no | 51.2% | Li et al., 2023 |
| Non-expert crowd workers | - | - | 50.7% | Chen et al., 2021 |
| Qwen3-1.7B, 3-shot (this model before training) | 1.7B | no | 29.1% | this repository |

A 1.7B model that runs on a normal CPU lands above ChatGPT and the original FinQA model, below GPT-4.
Fine-tuning is the significant gain; GRPO adds +0.3 points, inside the noise (p = 0.39), because on a model
already at 65% most questions gave all samples the same reward (`results/reward_hacking.md`).

**On a new page.** On a made-up report page written after training, the model answered 7 of 8
questions correctly; the miss and the full working are in [`docs/sample_case.md`](docs/sample_case.md).

**Does it work on other data?** Yes, once numbers are written the way it was trained. TAT-QA has different reports
and question writers, and the model never trained on it:

<!-- tatqa:start -->
### Out-of-domain test: TAT-QA arithmetic questions

| numbers written as | base, 3-shot | fine-tuned (SFT) | difference (95% CI) | McNemar p | n |
| --- | --- | --- | --- | --- | --- |
| 1,571.7 (as published) | 41.9% | 28.7% | -13.2 points (-17.7 to -8.7) | 2.5e-08 | 682 |
| 1571.7 (as in FinQA) | 42.1% | 74.0% | +32.0 points (+28.0 to +35.9) | 1.2e-49 | 682 |
<!-- tatqa:end -->

FinQA has no thousands commas, so the trained model miscopies `1,571.7` and its program fails to run. The second row
removes those commas from the page for both models; this fix was chosen after seeing the first row. The API and app now do the same.

**Is it repeatable?** Retraining SFT with two more seeds gives 64.4% and 64.9% against 65.0% (mean 64.8% ± 0.3).
96% of its correct answers use the same operations as the official solution, so they are not lucky guesses
(`results/robustness.md`).

<details><summary>Choosing the base model (validation)</summary>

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
</details>

<!-- inference:start -->
<!-- inference:end -->

**One test question, three systems.** The base model writes row names instead of numbers, so its
program cannot run; both trained models pick the right two numbers. More on the [examples page](https://huggingface.co/spaces/Suryanshu1000/finreason).

[![A FinQA test question answered by the base and trained models](docs/img/example.png)](https://huggingface.co/spaces/Suryanshu1000/finreason)

## How it works

[![Animated 3D diagram of how FinReason works](docs/how-it-works-3d.webp)](https://suryanshu24052006.github.io/Suryanshu24052006/#finreason)

<sub>Click the diagram to rotate it in 3D.</sub>

1. **Data:** FinQA's official splits; 10% of train held out by report page for every choice; test scored once.
2. **Interpreter** (`src/finreason/program.py`): ten operations, no `eval`; reproduces all 8,281 gold answers.
3. **SFT:** QLoRA (4-bit, LoRA r=16, all linear layers), loss on the program only, 200 steps × 16.
4. **GRPO:** from the SFT adapter, 4 samples per question, 120 steps; reward 1.0 correct, 0.1 valid but wrong.
5. **Scoring:** execution accuracy within relative 1e-3, with a lenient score (forgives ×100) beside it.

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
python scripts/prepare_tatqa.py                                   # then run_eval.py --data data/tatqa --split tatqa
python scripts/tatqa_report.py
```

Quantization notes: `docs/quantize.md`. Demo: `python app/app.py`. API: `uvicorn api.main:create_app_from_env --factory`
with `FINREASON_GGUF` set, or `docker build -t finreason .`.

## Limitations

- FinQA has been public since 2021, so large hosted models may have seen it during training. Base vs
  trained comparisons use the same model and the same questions, so they stay fair.
- About 5% of pages are trimmed to fit the context budget; accuracy on those is reported separately.
- Execution accuracy can count a wrong program as right when it happens to give the same number.
- One small model, trained on one dataset; TAT-QA covers its arithmetic questions only. SFT was rerun with three seeds (65.0%, 64.4%, 64.9%) and lucky
  matches were audited (`results/robustness.md`); GRPO ran once, for a short budget.

## Project layout

`src/finreason/` data, program, prompts, metrics, stats, generate, evaluate, sft, reward, grpo,
rollouts, export, bench, report · `scripts/` one command per stage · `api/` FastAPI service ·
`app/` Gradio app · `scripts/build_showcase.py` the examples page · `notebooks/` GRPO on Kaggle/Colab · `results/` every reported number.
