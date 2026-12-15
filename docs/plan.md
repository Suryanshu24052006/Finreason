# FinReason Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train a ~1.5B open LLM (SFT, then GRPO) to answer FinQA numeric questions by writing a FinQA program that a safe interpreter executes; evaluate it rigorously against baselines; quantize and serve it with an API and a live demo.

**Architecture:** A small Python package `finreason` with one module per concern (data, program interpreter, prompts, metrics/stats, generation, training, reward, export/bench). Scripts in `scripts/` run one stage each and write files under `results/` and `runs/`. The API (`api/`) and the Space demo (`app/`) reuse the package. Every model output goes through `extract_program` → `execute` → `answers_match`, so all systems are scored the same way.

**Tech Stack:** Python 3.13 (package supports ≥3.11), PyTorch, transformers, peft, trl, bitsandbytes, datasets, scipy, numpy, fastapi, uvicorn, gradio, llama-cpp-python (demo only), pytest, ruff, GitHub Actions.

**Spec:** `docs/specs/2026-12-15-finreason-design.md`

## Global Constraints

- Commit messages, PR bodies, README and docs contain **no AI attribution of any kind** (no AI co-author trailers and no tool-generated footers). Git author is the user.
- No API keys in code, config or tests. The hosted baseline reads `GROQ_API_KEY` from the environment; if unset, that system is reported as "not run".
- Model-written programs are executed only by the whitelisted interpreter in `program.py`. Never `eval`/`exec`.
- Token budget: 2,048 tokens for prompt + answer (max new tokens 256, prompt ≤ 1,792).
- Splits: official FinQA train/dev/test. Validation = 10% of train, chosen with seed 42 by example id. All choices use validation. **Test is scored once per final system**, by `scripts/run_eval.py --split test`.
- Seeds fixed at 42 everywhere (python, numpy, torch, data shuffles).
- Answer match: numbers correct iff `math.isclose(pred, gold, rel_tol=1e-3, abs_tol=1e-4)`; `"yes"/"no"` answers by exact string match. A second, lenient metric also accepts `pred*100` or `pred/100` (percent/scale slips) and is reported separately, never as the headline.
- Base model candidates: `Qwen/Qwen2.5-1.5B-Instruct` and `Qwen/Qwen3-1.7B` (both Apache-2.0); the stronger one zero-shot on validation is kept.
- Everything except GRPO must run on the RTX 4050 (6 GB). GRPO runs in `notebooks/grpo_kaggle.ipynb` on Kaggle/Colab, run by the user.
- CI runs on CPU only; tests that need downloaded data or a GPU are marked `@pytest.mark.data` / `@pytest.mark.gpu` and skipped in CI.

## Review Focus

1. **Model output with no parseable program** (empty, prose only, unclosed parentheses): scored as `invalid_program`, never a crash. Pinned in Task 3 and Task 4.
2. **Programs that fail at run time** (`#3` before step 3 exists, divide by zero, unknown op, table row not found): `ProgramError`, scored as `runtime_error`. Pinned in Task 2.
3. **Numbers as written in reports**: `1,234`, `$1,234.5`, `12.5%`, `(1,234)` for negatives, `-`, `n/a` cells. `parse_number` handles these or returns `None`. Pinned in Task 2.
4. **Contexts over budget, including a table that alone exceeds it**: question and table header always kept; text trimmed first, then table rows from the bottom; the example is flagged `trimmed`. Pinned in Task 3.
5. **API given empty or oversized input**: 422 with a message, not 500; requests over the token budget get 413. Pinned in Task 9.

---

### Task 1: Project scaffold and FinQA data loader

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `.github/workflows/ci.yml`, `src/finreason/__init__.py`, `src/finreason/data.py`, `scripts/download_data.py`, `tests/conftest.py`, `tests/test_data.py`, `tests/fixtures/finqa_sample.json` (3 real-shaped examples written by hand: one table-only, one text-only, one `greater` yes/no)

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Example: id: str; pre_text: list[str]; table: list[list[str]]; post_text: list[str]; question: str; program: str; answer: float | str; gold_inds: dict[str, str]`
  - `FINQA_URLS: dict[str, str]` — `https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/{train,dev,test}.json`
  - `download_finqa(dest: Path) -> dict[str, Path]` — downloads once, verifies SHA-256 recorded in `data/CHECKSUMS` on first download, re-verifies after.
  - `load_split(path: Path) -> list[Example]` — maps `qa.question`, `qa.program`, `qa.exe_ans`, `qa.gold_inds`.
  - `train_val_split(examples: list[Example], val_frac: float = 0.1, seed: int = 42) -> tuple[list[Example], list[Example]]` — deterministic by sorted id.

- [ ] **Step 1:** `git init`; `pyproject.toml` (package `finreason`, src layout, extras `train` = torch/transformers/peft/trl/bitsandbytes/datasets, `serve` = fastapi/uvicorn/gradio, `dev` = pytest/ruff); pytest markers `data`, `gpu`; `.gitignore` with `data/`, `runs/`, `models/`, `*.gguf`, `.env`.
- [ ] **Step 2: Write failing tests** in `tests/test_data.py`:
  - `test_load_split_fixture`: loads the fixture; 3 examples; first has `answer == pytest.approx(<fixture value>)`, `table[0]` is the header row.
  - `test_train_val_split_deterministic`: two calls give identical id lists; sizes 90/10 for 100 synthetic examples; no overlap.
  - `test_yes_no_answer_kept_as_string`: the `greater` example has `answer == "yes"`.
- [ ] **Step 3:** Run `pytest tests/test_data.py -v` → FAIL (module missing).
- [ ] **Step 4:** Implement `data.py` and `scripts/download_data.py` (`python scripts/download_data.py --dest data/finqa`).
- [ ] **Step 5:** Run `pytest -v` → PASS. Run `python scripts/download_data.py --dest data/finqa` → prints three paths and counts (expected ≈ 6,251 / 883 / 1,147).
- [ ] **Step 6:** CI workflow: Python 3.11 and 3.13, `pip install -e .[dev]`, `ruff check .`, `pytest -m "not data and not gpu"`.
- [ ] **Step 7: Commit** `git add -A && git commit -m "Project scaffold and FinQA loader"`

### Task 2: FinQA program interpreter

**Files:**
- Create: `src/finreason/program.py`, `tests/test_program.py`

**Interfaces:**
- Consumes: `Example` (Task 1)
- Produces:
  - `class ProgramError(Exception)`
  - `OPS = {"add","subtract","multiply","divide","exp","greater","table_max","table_min","table_sum","table_average"}`
  - `CONSTANTS = {"const_1": 1, "const_2": 2, "const_3": 3, "const_4": 4, "const_5": 5, "const_6": 6, "const_7": 7, "const_10": 10, "const_12": 12, "const_100": 100, "const_1000": 1000, "const_10000": 10000, "const_100000": 100000, "const_1000000": 1000000, "const_10000000": 10000000, "const_1000000000": 1000000000, "const_m1": -1}`
  - `parse_number(text: str) -> float | None` — strips `$`, `,`, `%`, whitespace; `(x)` → `-x`; returns `None` for `-`, `n/a`, empty.
  - `@dataclass class Step: op: str; args: tuple[str, str]`
  - `parse_program(text: str) -> list[Step]` — splits `op(a, b), op(c, d)`; raises `ProgramError` on bad syntax or unknown op.
  - `execute(text: str, table: list[list[str]]) -> float | str` — `#n` refers to step n's result; `table_*` ops take a row name (case-insensitive, whitespace-normalized match on column 0) and `none`; `greater` returns `"yes"`/`"no"`; any failure raises `ProgramError`.

- [ ] **Step 1: Write failing tests:**
  - `test_parse_number` parametrized: `"1,234"→1234.0`, `"$1,234.5"→1234.5`, `"12.5%"→12.5`, `"(1,234)"→-1234.0`, `"-"→None`, `"n/a"→None`.
  - `test_two_step_program`: `execute("subtract(5829, 5735), divide(#0, 5735)", [])` ≈ `0.01639`.
  - `test_constants`: `execute("multiply(0.25, const_100)", [])` == 25.
  - `test_table_average`: table `[["", "2019", "2018"], ["net sales", "$100", "$50"]]`, `execute("table_average(net sales, none)", t)` == 75.
  - `test_greater_yes_no`: `execute("greater(3, 2)", [])` == `"yes"`.
  - `test_errors` parametrized → `ProgramError`: `"divide(1, 0)"`, `"add(#1, 2)"`, `"foo(1, 2)"`, `"add(1, 2"`, `""`, `"table_sum(missing row, none)"` with the table above.
  - `@pytest.mark.data test_gold_programs_reproduce_answers`: over all train examples, `answers_match(execute(ex.program, ex.table), ex.answer)` (import from Task 4 — if Task 4 is not done yet, inline `math.isclose(rel_tol=1e-3, abs_tol=1e-4)`); assert rate ≥ 0.99 and write the failing ids to `results/interpreter_mismatches.txt`.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement `program.py`. Parse with a regex over `op(arg, arg)` groups; no `eval`.
- [ ] **Step 4:** Run `pytest tests/test_program.py -v` → PASS; run `pytest -m data tests/test_program.py` → PASS, rate printed.
- [ ] **Step 5: Commit** `"Whitelisted FinQA program interpreter"`

### Task 3: Prompt building, context trimming, output parsing

**Files:**
- Create: `src/finreason/prompts.py`, `scripts/token_stats.py`, `tests/test_prompts.py`

**Interfaces:**
- Consumes: `Example`, `parse_program`
- Produces:
  - `SYSTEM_PROMPT: str` — states the task, lists the operations and constants, and requires the final line `Program: <program>`.
  - `table_to_markdown(table: list[list[str]]) -> str`
  - `@dataclass class Context: text: str; trimmed: bool`
  - `build_context(ex: Example, count_tokens: Callable[[str], int], budget: int = 1792) -> Context` — order: pre_text, table, post_text, question. Trim policy: drop pre_text sentences from the start and post_text sentences from the end alternately until it fits; if still over, drop table body rows from the bottom (header kept); `trimmed=True` if anything was dropped.
  - `build_messages(ex: Example, count_tokens, few_shot: list[Example] = []) -> list[dict]` — chat messages; few-shot examples as user/assistant pairs with `Program: <gold>`.
  - `target_text(ex: Example) -> str` — `"Program: " + ex.program` (SFT target).
  - `extract_program(output: str) -> str | None` — last `Program:` line, stripped; `None` if absent or `parse_program` fails.

- [ ] **Step 1: Write failing tests:**
  - `test_table_to_markdown`: header row then `|---|` separator; cell pipes escaped.
  - `test_context_fits_untrimmed`: whitespace word counter, large budget → `trimmed is False`, all parts present in order.
  - `test_context_trims_text_first`: budget just above table+question size → table intact, `trimmed is True`, result ≤ budget.
  - `test_context_huge_table`: table alone over budget → header row and question present, result ≤ budget, `trimmed is True`.
  - `test_extract_program`: `"blah\nProgram: add(1, 2)"` → `"add(1, 2)"`; two `Program:` lines → the last; `"no program here"` → `None`; `"Program: add(1, 2"` → `None`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS.
- [ ] **Step 5:** `scripts/token_stats.py --model Qwen/Qwen2.5-1.5B-Instruct` writes `results/token_stats.md` (percentiles of prompt length; % over 1,792). Run it once after downloading data.
- [ ] **Step 6: Commit** `"Prompt building, context trimming and program extraction"`

### Task 4: Metrics, error taxonomy and significance tests

**Files:**
- Create: `src/finreason/metrics.py`, `src/finreason/stats.py`, `tests/test_metrics.py`, `tests/test_stats.py`

**Interfaces:**
- Consumes: `Example`, `execute`, `ProgramError`, `extract_program`
- Produces:
  - `answers_match(pred: float | str, gold: float | str) -> bool` and `answers_match_lenient(pred, gold) -> bool` (Global Constraints values).
  - `@dataclass class Scored: id: str; program: str | None; pred: float | str | None; correct: bool; correct_lenient: bool; error: Literal["ok","invalid_program","runtime_error","wrong_answer"]; source: Literal["table","text","both"]; steps: int; trimmed: bool`
  - `score_output(ex: Example, output: str, trimmed: bool) -> Scored` — `source` from `gold_inds` keys (`table_*` vs `text_*`); `steps` = number of gold program steps.
  - `summarize(rows: list[Scored]) -> dict` — accuracy, lenient accuracy, valid-program rate, accuracy by `source` and by `steps` (1, 2, 3+), error counts.
  - `mcnemar_exact(a: list[bool], b: list[bool]) -> float` (two-sided, binomial on discordant pairs via `scipy.stats.binomtest`).
  - `paired_bootstrap_diff(a: list[bool], b: list[bool], n: int = 10000, seed: int = 42) -> tuple[float, float, float]` — (diff, lo, hi) for accuracy(a) − accuracy(b), 95% percentile CI.

- [ ] **Step 1: Write failing tests:**
  - `test_answers_match`: `(0.016391, 0.01639)` True; `(1.0, 1.01)` False; `("yes","yes")` True; `("yes", 1.0)` False; lenient `(1.639, 0.01639)` True, strict False.
  - `test_score_output_categories`: invalid output → `error=="invalid_program"`, `correct False`; `"Program: divide(1, 0)"` → `"runtime_error"`; right program → `"ok"`, `correct True`.
  - `test_summarize`: 4 hand-made rows → accuracy 0.5, by-source keys present.
  - `test_mcnemar`: identical lists → p == 1.0; a all True, b all False, n=20 → p < 1e-5.
  - `test_bootstrap`: a all True, b all False → diff 1.0, lo == hi == 1.0; seed fixed → same output twice.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS.
- [ ] **Step 5: Commit** `"Answer matching, error taxonomy and paired significance tests"`

### Task 5: Generation backends and the evaluation runner

**Files:**
- Create: `src/finreason/generate.py`, `scripts/run_eval.py`, `scripts/summarize_results.py`, `tests/test_generate.py`, `tests/test_run_eval.py`

**Interfaces:**
- Consumes: Tasks 1–4.
- Produces:
  - `class Generator(Protocol): name: str; def generate(self, batch: list[list[dict]]) -> list[str]`
  - `HFGenerator(model_id: str, adapter: str | None = None, load_4bit: bool = False, batch_size: int = 8, max_new_tokens: int = 256)` — greedy, left padding, chat template; `count_tokens(text) -> int`.
  - `GroqGenerator(model: str = "llama-3.3-70b-versatile")` (check Groq's model list at build time and use the current ~70B model if this one is retired; record the id used in `results/summary.md`) — OpenAI-compatible HTTPS endpoint `https://api.groq.com/openai/v1/chat/completions`, key from `GROQ_API_KEY`, retries with backoff on 429; raises `MissingKeyError` if unset.
  - `FakeGenerator(outputs: dict[str, str])` for tests.
  - `run_eval(examples, generator, count_tokens, few_shot, out_path: Path) -> list[Scored]` — resumable: skips ids already in `out_path` JSONL; writes one JSON line per example (id, raw output, Scored fields, latency_ms).
  - CLI: `python scripts/run_eval.py --system {base-zero,base-few,sft,grpo,hosted} --model ID [--adapter PATH] --split {val,dev,test} [--limit N]` → `results/<split>/<system>.jsonl`. `--split test` prompts "Test split: scored once. Continue? [y/N]" unless `--yes`.
  - `python scripts/summarize_results.py --split test` → `results/summary.md`: table of systems (accuracy with bootstrap CI, lenient accuracy, valid %, by source, by steps) and pairwise lines `X vs Y: +d (95% CI lo..hi), McNemar p=...` for base-zero→sft, sft→grpo, grpo→hosted. Missing systems shown as "not run".
- [ ] **Step 1: Write failing tests:** `test_run_eval_with_fake` (3 fixture examples, fake outputs right/invalid/runtime → JSONL has 3 lines, accuracy 1/3); `test_run_eval_resumes` (second call with a fake that raises if called → no new lines); `test_groq_missing_key` (env without key → `MissingKeyError`); `test_summary_marks_not_run`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS.
- [ ] **Step 5 (user's GPU, checkpoint from spec §5.6):** run `base-zero` on `val` for both candidate models (`--limit 300` first). Keep the model with higher validation accuracy; record the choice in `results/model_choice.md`. If both have < 5% valid programs, stop and revisit the prompt format before Task 6.
- [ ] **Step 6: Commit** `"Generation backends and resumable evaluation runner"`

### Task 6: Supervised fine-tuning (QLoRA)

**Files:**
- Create: `src/finreason/sft.py`, `configs/sft.yaml`, `scripts/train_sft.py`, `tests/test_sft_smoke.py`

**Interfaces:**
- Consumes: `build_messages`, `target_text`, `train_val_split`.
- Produces:
  - `build_sft_dataset(examples, tokenizer, budget=1792) -> datasets.Dataset` with `messages` (system, user, assistant=`target_text`) for TRL `SFTTrainer` with assistant-only loss.
  - `train_sft(cfg: dict) -> Path` — returns adapter dir `runs/<name>/adapter`; writes `config.yaml`, `git_commit.txt`, `metrics.jsonl` (loss), and `val_accuracy.json` (via `run_eval` on validation at the end). If `mlflow` is installed, also log params and metrics to a local `mlruns/` (git-ignored); the plain files stay the source of truth.
  - `configs/sft.yaml` defaults: `lora_r: 16, lora_alpha: 32, lora_dropout: 0.05, target_modules: all-linear, load_4bit: true, bnb_4bit_quant_type: nf4, compute_dtype: bfloat16, lr: 2.0e-4, scheduler: cosine, warmup_ratio: 0.03, epochs: 2, per_device_batch: 2, grad_accum: 8, max_length: 2048, gradient_checkpointing: true, seed: 42`.
- [ ] **Step 1: Write failing test** `test_sft_smoke` (CPU): tiny random causal LM from `hf-internal-testing` (set a minimal chat template if missing), `load_4bit: false`, 3 fixture examples, `max_steps: 2` → adapter dir exists and `metrics.jsonl` has 2 loss rows.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS.
- [ ] **Step 5 (user's GPU):** `python scripts/train_sft.py --config configs/sft.yaml --model <chosen>`; then `run_eval.py --system sft --split val`. Tune at most lr ∈ {1e-4, 2e-4} and epochs ∈ {1, 2, 3} on validation only; record runs in `results/sft_runs.md`.
- [ ] **Step 6: Commit** `"QLoRA supervised fine-tuning"`

### Task 7: Reward function and GRPO

**Files:**
- Create: `src/finreason/reward.py`, `src/finreason/grpo.py`, `configs/grpo.yaml`, `scripts/train_grpo.py`, `notebooks/grpo_kaggle.ipynb`, `scripts/inspect_rollouts.py`, `tests/test_reward.py`

**Interfaces:**
- Consumes: `extract_program`, `execute`, `answers_match`, SFT adapter path.
- Produces:
  - `reward(output: str, ex: Example) -> float` — `1.0` if correct; `0.1` if a valid program executes but is wrong; `0.0` if invalid or runtime error.
  - `train_grpo(cfg: dict, sft_adapter: Path) -> Path` — TRL `GRPOTrainer`, starts from the SFT adapter; logs reward mean, KL, completion length, invalid-program rate per step to `runs/<name>/metrics.jsonl`; saves sampled completions every 50 steps to `runs/<name>/rollouts.jsonl`.
  - `configs/grpo.yaml` defaults: `num_generations: 4, max_completion_length: 256, beta: 0.04, lr: 5.0e-6, temperature: 0.9, per_device_batch: 4, grad_accum: 4, max_steps: 500, load_4bit: true, seed: 42`.
  - `scripts/inspect_rollouts.py` → `results/reward_hacking.md`: share of correct-reward completions whose program is a single step copying a number from the question; yes/no balance on `greater` questions vs gold; completion length trend.
- [ ] **Step 1: Write failing tests** `test_reward` parametrized: correct → 1.0; valid but wrong → 0.1; `"Program: divide(1, 0)"` → 0.0; no program → 0.0.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement `reward.py`, `grpo.py`, script, notebook (clones the repo, installs `.[train]`, downloads data, pulls the SFT adapter from the HF Hub or a Kaggle dataset, runs `train_grpo`, pushes the GRPO adapter). **Step 4:** Run → PASS.
- [ ] **Step 5 (user, Kaggle/Colab):** run the notebook; then locally `run_eval.py --system grpo --split val`; run `inspect_rollouts.py`. If GRPO does not finish in budget, record the attempt (curves, failure) in `results/grpo_attempt.md`. That is the spec's fallback deliverable.
- [ ] **Step 6: Commit** `"Execution-reward GRPO training"`

### Task 8: Final evaluation, export, quantization and cost benchmark

**Files:**
- Create: `src/finreason/export.py`, `src/finreason/bench.py`, `scripts/export_model.py`, `scripts/bench.py`, `tests/test_bench.py`, `docs/quantize.md`

**Interfaces:**
- Consumes: adapters from Tasks 6–7, `run_eval`.
- Produces:
  - `merge_adapter(base: str, adapter: Path, out: Path) -> Path` (bf16 merged model).
  - `docs/quantize.md`: exact llama.cpp commands: `python convert_hf_to_gguf.py <merged> --outtype f16`, `llama-quantize <f16.gguf> <q8_0.gguf> Q8_0`, `llama-quantize <f16.gguf> <q4_k_m.gguf> Q4_K_M`.
  - `LlamaCppGenerator(gguf: Path, n_threads: int)`, a `Generator` (Task 5) for GGUF files.
  - `cost_per_1k(hourly_usd: float, questions_per_hour: float) -> float` and `hosted_cost_per_1k(in_tokens: float, out_tokens: float, usd_per_m_in: float, usd_per_m_out: float) -> float`.
  - `scripts/bench.py` → `results/inference.md`: rows bf16 (GPU), Q8_0 and Q4_K_M (CPU and GPU where available): test accuracy, file size, peak memory, tokens/s, p50/p95 latency per question, cost per 1k questions. Prices are inputs in `configs/prices.yaml`, each with a source URL and date, filled in by hand.
- [ ] **Step 1: Write failing tests:** `test_cost_per_1k` (`hourly_usd=0.35, questions_per_hour=3500` → `0.1`); `test_hosted_cost` (1,000 in / 100 out tokens at $0.59/$0.79 per M → ≈ `0.669`).
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS.
- [ ] **Step 5 (user's GPU, once):** run `run_eval.py --split test --yes` for every final system, then `summarize_results.py --split test`, then export and `bench.py`.
- [ ] **Step 6: Commit** `"Final test evaluation, export and inference benchmark"`

### Task 9: FastAPI service with logging and metrics

**Files:**
- Create: `api/main.py`, `api/schemas.py`, `api/monitor.py`, `Dockerfile`, `tests/test_api.py`

**Interfaces:**
- Consumes: any `Generator` (GGUF in production, `FakeGenerator` in tests), `build_messages`, `extract_program`, `execute`, `program.parse_program`.
- Produces:
  - `POST /answer` body `{pre_text: str, table: list[list[str]], post_text: str, question: str}` → `{program: str | null, steps: list[{op, args, result}], answer: float | str | null, error: str | null, latency_ms: float, trimmed: bool}`.
  - `GET /health` → `{status: "ok", model: str}`; `GET /metrics` → request count, p50/p95 latency, invalid-program rate, runtime-error rate over the last 1,000 requests; `GET /monitor` → small HTML page with those numbers.
  - Each request logged as one JSON line to `logs/requests.jsonl` (no full context stored, only lengths, question hash, outcome, latency).
  - Model chosen by env `FINREASON_GGUF`; generator injected so tests use `FakeGenerator`.
- [ ] **Step 1: Write failing tests** with `fastapi.testclient`: valid request → 200 with program and answer; empty question → 422; context over the token budget even after trimming the table to its header → 413; fake model returns garbage → 200 with `error == "invalid_program"`; `/metrics` counts reflect the calls made.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement; Dockerfile (python:3.11-slim, install `.[serve]` and `llama-cpp-python`, model mounted at `/models`). **Step 4:** Run → PASS.
- [ ] **Step 5:** `docker build -t finreason .` succeeds (if Docker is available; otherwise note it in the README).
- [ ] **Step 6: Commit** `"Inference API with request logging and metrics"`

### Task 10: Hugging Face Space demo

**Files:**
- Create: `app/app.py`, `app/requirements.txt`, `app/README.md` (Space front matter: `sdk: gradio`), `app/examples.json` (8 short test-split pages chosen after Task 8, each under 1,000 prompt tokens), `tests/test_app_examples.py`

**Interfaces:**
- Consumes: the same pipeline as Task 9 (call the package directly, not over HTTP), `LlamaCppGenerator` with the Q4_K_M file downloaded from the HF Hub at start-up.
- Produces: a Gradio app: example picker or paste table + text, question box, streamed output, then the program, a step table (op, args, result), the final answer, and measured latency.
- [ ] **Step 1: Write failing test** `test_examples_valid`: every entry in `examples.json` has the four fields and its gold program executes to its gold answer.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS; run the app locally, ask 2 bundled questions.
- [ ] **Step 5 (user):** create the Space and model repo on HF with their own token (`huggingface-cli login`, done by the user), push `app/`, push adapter + GGUF with a model card (results table and caveats from the spec).
- [ ] **Step 6: Commit** `"Gradio demo for Hugging Face Spaces"`

### Task 11: README, interview notes, model card

**Files:**
- Create: `README.md`, `docs/interview_notes.md`, `MODEL_CARD.md`

**Interfaces:**
- Consumes: `results/summary.md`, `results/inference.md`, `results/reward_hacking.md`, `results/token_stats.md`.

- [ ] **Step 1:** README in the house style of FinSeek/RepoLens: CI badge, demo link, "In 30 seconds" bullets, the question, results table copied from `results/summary.md` and `results/inference.md`, reproduce commands per stage, limitations (contamination risk, trimming share, GRPO outcome, small model). No AI attribution anywhere.
- [ ] **Step 2:** `docs/interview_notes.md`: why GRPO not PPO, why a program instead of free-text answers, what the KL term does, what 4-bit costs and why, why validation-only tuning, how McNemar works, what reward hacking was seen.
- [ ] **Step 3:** Verify: `pytest -m "not data and not gpu"` passes; `ruff check .` clean; every number in README appears in a `results/` file; the git log carries no AI attribution.
- [ ] **Step 4: Commit** `"README, model card and interview notes"`
