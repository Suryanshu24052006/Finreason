# Base model choice (validation split, first 300 questions, greedy, non-thinking mode)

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
