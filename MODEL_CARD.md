---
license: apache-2.0
base_model: Qwen/Qwen3-1.7B
datasets: [FinQA]
tags: [finance, numerical-reasoning, grpo, qlora]
---

# FinReason 1.7B

**Code, training and full results:** [github.com/Suryanshu24052006/Finreason](https://github.com/Suryanshu24052006/Finreason) ·
**Worked examples:** [huggingface.co/spaces/Suryanshu1000/finreason](https://huggingface.co/spaces/Suryanshu1000/finreason)

| FinQA test split (1,147 questions) | Execution accuracy |
| --- | --- |
| Qwen3-1.7B, 3-shot (no training) | 29.1% |
| **FinReason SFT** (`lora-adapter`, `finreason-q8_0.gguf`) | **65.0%** |
| FinReason SFT + GRPO (`grpo-lora-adapter`) | 65.4% |

Files: `finreason-q8_0.gguf` (merged SFT model, 8-bit, runs on CPU with llama.cpp), `lora-adapter/` (SFT),
`grpo-lora-adapter/` (SFT + GRPO). The prompt format and interpreter are in the GitHub repository.

A LoRA adapter (and merged GGUF builds) for answering numeric questions about financial report
pages. Given the text and table of one page and a question, it writes a FinQA calculation program,
for example `subtract(5829, 5735), divide(#0, 5735)`, which the FinReason interpreter executes.

- **Training:** QLoRA supervised fine-tuning on the FinQA train split (minus a 10% validation
  split), then GRPO with an execution reward (1.0 correct, 0.1 valid but wrong, 0 invalid).
- **Evaluation:** execution accuracy on the FinQA test split; see the table above and
  `results/summary.md` in the GitHub repository.
- **Intended use:** a demo and a study of small-model fine-tuning and RL. Not financial advice;
  check every answer against the source.
- **Limitations:** one page at a time (no retrieval over whole reports); about 5% of FinQA pages
  exceed the context budget and are trimmed; trained on one dataset of US filings.
  Write numbers without thousands commas (1571.7, not 1,571.7): on TAT-QA, which it never trained on,
  that is the difference between 74.0% and 28.7% accuracy (`results/tatqa.md`).
- **Licences:** base model Apache-2.0; FinQA released under MIT by its authors (Chen et al., 2021).
