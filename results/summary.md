# Accuracy on the FinQA test split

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
