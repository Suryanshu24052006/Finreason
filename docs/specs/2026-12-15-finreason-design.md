# FinReason: a small LLM trained to answer numeric questions on financial reports (design)

Fine-tune and then RL-train a ~1.5B open model to answer questions like "what was the percentage
change in operating margin?" from a company report's table and text, show its calculation, and
serve it cheaply. Measured honestly against its base model and a large hosted model on accuracy,
latency and cost.

Status: approved and built. Update: the base model chosen on validation is Qwen3-1.7B
(`results/model_choice.md`); the validation split holds out whole report pages.
Original status: draft for approval. No code yet. Name and folder (`Downloads\finreason`) are placeholders.
The earlier Liftwise design (`Downloads\liftwise`) is kept on hold for data-science roles.

## 1. Why this project

Target: deep-learning / AI-ML engineer roles. Recent postings (NVIDIA new-grad inference role,
Indian startups hiring "LLM engineers", product companies like Amagi) repeatedly ask for:
1. fine-tuning open-weight models (PyTorch, Hugging Face, LoRA, DPO/RL);
2. rigorous evaluation frameworks;
3. cost / latency / accuracy trade-offs in inference (quantization, compression, vLLM);
4. deployment and monitoring (FastAPI, Docker, MLflow, drift).

The portfolio covers RAG and retrieval (FinSeek, RepoLens), time-series deep learning (DeepLOB),
computer vision, tabular ML and backends, but has **no generative model trained by the user and no
inference-optimization work** (items 1 and 3). This project fills both, and extends the existing
finance story (FinSeek, DeepLOB, FraudWatch, CreditLens).

The question it answers, as a company would ask it: **can a 1.5B model we train and host ourselves
answer analysts' numeric questions on financial reports about as well as a large API model, at a
fraction of the cost and latency?**

## 2. Goals, non-goals, anti-goals

Goals
- Supervised fine-tuning (QLoRA) of a ~1.5B instruct model on FinQA, then RL with GRPO using a
  verifiable reward (does the executed answer match the gold number).
- The model writes a short calculation **program** (FinQA's own small language:
  `subtract(5829, 5735), divide(#0, 5735)`), which a deterministic interpreter executes. The LLM
  picks the numbers and operations; Python does the arithmetic. Shown to the user as the working.
- An evaluation harness: execution accuracy (numeric match with tolerance), program validity,
  breakdown by question type (table-only, text-only, both; number of steps), paired significance
  tests (McNemar + bootstrap CI), error taxonomy (wrong number picked, wrong operation, invalid
  program, unit/percent/scale errors).
- Systems compared: base zero-shot, base few-shot, SFT, SFT+GRPO, and a large hosted model
  (only if the user sets a free-tier key themselves).
- Inference study: bf16 vs 8-bit vs 4-bit (GGUF) on accuracy, memory, tokens/s, p50/p95 latency and
  cost per 1,000 questions, against the hosted model's price and latency.
- Live demo (Hugging Face Space, CPU, quantized model) and a FastAPI service with Docker,
  request logging and a simple monitoring view (latency, invalid-program rate, answer distribution).
- Model + adapter + model card on the Hugging Face Hub. README in the house style.

Non-goals
- Retrieving pages from whole PDF reports (FinQA gives the relevant page; full-PDF retrieval is
  FinSeek/RepoLens territory and a possible future extension).
- Beating the FinQA leaderboard with large models.
- Training a model from scratch or writing GPU kernels.

Anti-goals (failure even if it runs)
- Any number tuned on the test split it is reported on.
- Claiming the RL gain without a significance test, or hiding reward hacking if it happens.
- A demo that runs model-written code: only the fixed program language is executed, by a
  whitelisted interpreter, never `eval`.

## 3. Constraints
- Laptop: RTX 4050 (6 GB), Windows 11, Python 3.13. SFT and evaluation run locally.
  GRPO needs several sampled answers per question; if it does not fit in 6 GB at useful speed,
  it runs on free Kaggle GPUs (T4 ×2, about 30 h/week) or Colab, from the same code and a notebook.
- vLLM does not run natively on Windows: local generation uses Hugging Face `generate`
  (batched); vLLM numbers, if any, come from Kaggle/Colab or WSL2.
- Free hosting only (HF Spaces CPU tier). No API keys handled by the builder; the hosted-model
  baseline reads a key from an environment variable the user sets, and is marked "not run" without it.
- About 4–5 weeks part-time. Commits carry no AI co-author or "Generated with" lines.

## 4. Approaches considered

| Option | Trade-off |
| --- | --- |
| **A. SFT + GRPO on FinQA with a program interpreter, 1.5B model (chosen)** | Covers fine-tuning, RL, eval and inference in one; objective metric; fits free compute. RL on small GPUs is fiddly and the gain over SFT may be modest. |
| B. SFT only, answers as free text | Simpler and faster, but no RL (the most current skill) and arithmetic mistakes by the LLM blur what is being measured. |
| C. Build an LLM inference engine from scratch | Best for GPU/infra roles, but less practical-looking, no training, and similar projects already exist. |

Dataset: **FinQA** (about 8.3k questions written by finance experts over S&P 500 earnings reports,
with gold programs and answers; standard train/dev/test split). Considered: TAT-QA (similar,
less clean programs), ConvFinQA (multi-turn, harder to demo). FinQA first; TAT-QA as an optional
out-of-domain check (does the model generalize to a different dataset without training on it).

Base model: a ~1.5B instruct model with a permissive licence (e.g. Qwen2.5-1.5B-Instruct or a newer
Qwen 1.5–2B model); the builder compares two candidates zero-shot on the validation split and
keeps the stronger one.

## 5. What gets built

### 5.1 Data and program language
- Load FinQA from its official release; cache in `data/` (git-ignored) with a checksum.
- Serialize each example: text before the table, the table as Markdown, text after, the question.
  Truncate long context the same way everywhere (keep the table whole).
- Interpreter for FinQA's operations (add, subtract, multiply, divide, exp, greater, table_max,
  table_min, table_sum, table_average, `#n` references, constants). Unit tests check it reproduces
  the gold answer from the gold program on the training set (target ≥ 99%; list exceptions).
- Split: official train for training; ~10% of train held out as validation for every choice;
  official dev as a second check; official **test scored once** at the end.

### 5.2 Training
- SFT: QLoRA (4-bit NF4, bf16 compute, LoRA on all linear layers), target = the gold FinQA
  program in a fixed format (FinQA has no reasoning text, and generating some would need an API).
  Loss on the answer only.
- GRPO (TRL): start from the SFT adapter; reward = 1 if the executed program matches the gold
  answer within tolerance, small format reward for a parseable program, 0 otherwise; a few samples
  per question; KL to the SFT model. Log reward, KL, answer length and invalid-program rate.
- Reward-hacking watch: check samples for degenerate patterns (e.g. copying a number from the
  question, always-yes on comparison questions) and report what is found.
- Each run writes config, git commit, curves and validation accuracy to `runs/<name>/`
  (MLflow locally; plain files are the source of truth). Fixed seeds.

### 5.3 Evaluation
- Metrics: execution accuracy (relative tolerance, percent/scale normalization documented),
  program validity, accuracy by question type and number of steps.
- Paired tests between systems on the same questions (McNemar exact + bootstrap 95% CI).
- Per-question predictions saved as JSONL; `results/summary.md` generated from them.
- Caveat in README: FinQA has been public since 2021, so large hosted models may have seen it;
  base-vs-trained comparisons stay fair, hosted-model numbers may be inflated.

### 5.4 Inference and serving
- Merge adapter, export bf16, 8-bit and 4-bit (GGUF Q4_K_M via llama.cpp).
- For each: test accuracy, model size, peak memory, tokens/s, p50/p95 latency on the 4050 and on
  CPU; cost per 1,000 questions (own hardware estimate vs hosted model's public price).
- FastAPI service: `POST /answer` (context + question → program, answer, latency), Docker image,
  structured request logs, a `/metrics` endpoint and a small monitoring page.
- Demo (Gradio on HF Space, chosen GGUF): pick an example report page or paste a table and text,
  ask a question, see the program, each step's result, and the final answer.

### 5.5 Engineering
- Layout: `src/finreason/` (data, program, prompts, sft, grpo, generate, evaluate, stats, export),
  `scripts/`, `api/`, `app/`, `notebooks/` (Kaggle/Colab for GRPO and reproduction), `tests/`,
  `results/`.
- Tests: interpreter (every operation, references, malformed programs), answer normalization,
  prompt serialization, reward function, McNemar/bootstrap, API contract, and a tiny end-to-end
  SFT + eval smoke run on a tiny model on CPU.
- GitHub Actions CI on CPU.

### 5.6 Decisions settled after review (my calls, change any)
- **Success bar.** Judged on rigour, not on hitting a number. No promise to match the hosted
  model; the README reports the gap whatever it is. The plan is evaluation-first, with an early
  checkpoint: after the base-model evaluation, if both candidates score very low (near zero valid
  programs), revisit prompt format or model size before training.
- **GRPO.** Must be attempted and reported; a small or null gain over SFT is an acceptable
  result. Fallback deliverable if it does not run in the free GPU budget: SFT results plus a
  documented GRPO attempt (curves, what failed). GRPO goes straight to Kaggle/Colab rather than
  spending effort squeezing it into 6 GB.
- **Who runs what.** The builder writes the code, scripts and notebooks; the user runs the GPU
  notebooks on their own Kaggle/Colab account. SFT, evaluation and export run locally, so
  everything except GRPO is reproducible on the laptop.
- **Hosted baseline.** Default: a ~70B open model on Groq's free tier (e.g. Llama 3.3 70B), same
  prompt and parser; cost from Groq's public paid price per token. Without the user's key the row
  says "not run" and the cost table compares self-hosting against the published price only.
- **Cost method.** Self-hosted cost per 1,000 questions = hourly price of a comparable cloud GPU
  (a public on-demand T4/L4 price, cited) ÷ measured throughput; CPU cost the same way. The free
  HF Space is the demo, not the cost basis.
- **Context length.** First measure FinQA's token-length distribution. Budget: 2,048 tokens for
  prompt + answer. Over budget: keep the question and the whole table, trim pre/post text sentences
  from the far ends, and report how many examples were trimmed. Gold "supporting facts" are never
  used at test time.
- **Demo speed.** 1.5B at Q4 on 2 free vCPUs will take seconds to tens of seconds on a long
  context. The demo bundles shorter example pages, streams output and shows the measured latency.
  If it is far too slow, a 0.5B distilled variant is an option, reported as such.

## 6. What success looks like
- README states, with intervals: SFT gain over base, GRPO gain over SFT, gap to the hosted model,
  and cost/latency per quantization level. Gains that are not significant are reported as such.
- Live demo link that answers the bundled examples on the free CPU tier, with the measured latency
  shown (expected well under 30 s; streaming output so it feels responsive).
- Every number reproducible from one command per stage or the notebook.
- A "questions I expect in interviews" note (why GRPO not PPO, why a program instead of free text,
  what the KL term does, why 4-bit loses or keeps accuracy).

## 7. Left to the builder
- Exact hyperparameters, chosen on validation only.
- Prompt wording and few-shot examples (from train).
- Number of GRPO samples per question and run length, within the free GPU budget.
- Demo layout and the example pages bundled with it.
