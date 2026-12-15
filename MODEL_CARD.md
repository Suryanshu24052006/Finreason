---
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
datasets: [FinQA]
tags: [finance, numerical-reasoning, grpo, qlora]
---

# FinReason 1.5B

A LoRA adapter (and merged GGUF builds) for answering numeric questions about financial report
pages. Given the text and table of one page and a question, it writes a FinQA calculation program,
for example `subtract(5829, 5735), divide(#0, 5735)`, which the FinReason interpreter executes.

- **Training:** QLoRA supervised fine-tuning on the FinQA train split (minus a 10% validation
  split), then GRPO with an execution reward (1.0 correct, 0.1 valid but wrong, 0 invalid).
- **Evaluation:** execution accuracy on the FinQA test split; see the results table in the
  repository README (`results/summary.md`).
- **Intended use:** a demo and a study of small-model fine-tuning and RL. Not financial advice;
  check every answer against the source.
- **Limitations:** one page at a time (no retrieval over whole reports); about 5% of FinQA pages
  exceed the context budget and are trimmed; trained and tested on one dataset of US filings.
- **Licences:** base model Apache-2.0; FinQA released under MIT by its authors (Chen et al., 2021).
