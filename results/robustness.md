# Robustness checks (test split)

## SFT across seeds

Same data, config and steps; only the random seed changes (LoRA init, data order).

| run | accuracy |
| --- | --- |
| sft | 65.0% |
| sft-seed1 | 64.4% |
| sft-seed2 | 64.9% |

Mean 64.8% ± 0.3 (sample std over 3 seeds).

## Possibly lucky matches

Correct answers whose operation sequence differs from the gold program's.

| system | correct | same operations as gold | different operations |
| --- | --- | --- | --- |
| base-zero | 128 | 108 (84%) | 20 (16%) |
| base-few | 334 | 315 (94%) | 19 (6%) |
| sft | 746 | 713 (96%) | 33 (4%) |
| grpo | 750 | 718 (96%) | 32 (4%) |
