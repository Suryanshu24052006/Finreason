# Sample case: a new report page

A made-up annual-report page for an illustrative company, "Sample Co.", written after training,
so the model has never seen it. The trained FinReason model (SFT, merged weights) answered
8 questions about it with greedy decoding, the same settings as the test-set evaluation.
Each answer is a calculation program; Python runs it, so the working below is exactly what produced
the number.

**Result: 7 of 8 correct** (2.7 s for all 8 on an RTX 4050 laptop GPU).

## The page

**Text before the table**

Sample Co. designs and sells home appliances in North America and Europe. Net revenue grew in 2024 on higher unit volumes and new product launches. The following table summarises selected financial data (in millions of dollars):

|  | 2024 | 2023 | 2022 |
|---|---|---|---|
| net revenue | $ 4812 | $ 4350 | $ 3975 |
| cost of revenue | 2946 | 2701 | 2512 |
| operating income | 731 | 612 | 540 |
| net income | 498 | 421 | 377 |
| total debt | 1250 | 1400 | 1525 |
| total assets | 6980 | 6520 | 6110 |

**Text after the table**

Research and development expense was $212 million in 2024 and $188 million in 2023. During 2024 the company repurchased 2.1 million shares of common stock for $96 million.

## Questions and answers

| question | program written by the model | working (run by Python) | answer | expected | |
| --- | --- | --- | --- | --- | --- |
| what was the percentage change in net revenue from 2023 to 2024? | `subtract(4812, 4350), divide(#0, 4350)` | subtract(4812, 4350) = 462 → divide(#0, 4350) = 0.10621 | 0.10621 | 0.10621 ((4812 - 4350) / 4350) | ✓ |
| what was the operating margin in 2024? | `divide(731, 4812)` | divide(731, 4812) = 0.15191 | 0.15191 | 0.15191 (731 / 4812) | ✓ |
| what was the gross margin in 2024? | `divide(4812, 4812)` | divide(4812, 4812) = 1 | 1 | 0.38778 ((4812 - 2946) / 4812) | ✗ |
| what was the ratio of total debt to total assets in 2024? | `divide(1250, 6980)` | divide(1250, 6980) = 0.17908 | 0.17908 | 0.17908 (1250 / 6980) | ✓ |
| what was the average net income from 2022 to 2024? | `add(498, 421), add(#0, 377), divide(#1, const_3)` | add(498, 421) = 919 → add(#0, 377) = 1,296 → divide(#1, const_3) = 432 | 432 | 432 ((498 + 421 + 377) / 3) | ✓ |
| what was the percentage decrease in total debt from 2022 to 2024? | `subtract(1250, 1525), divide(#0, 1525)` | subtract(1250, 1525) = -275 → divide(#0, 1525) = -0.18033 | -0.18033 | -0.18033 ((1250 - 1525) / 1525) | ✓ |
| by how much did research and development expense increase from 2023 to 2024? | `subtract(212, 188)` | subtract(212, 188) = 24 | 24 | 24 (212 - 188) | ✓ |
| what was the average price paid per repurchased share? | `divide(96, 2.1)` | divide(96, 2.1) = 45.714 | 45.714 | 45.714 (96 / 2.1) | ✓ |

Percentages are fractions, as in FinQA (0.106 = 10.6%). ✓ = within 0.1% of the expected answer.

**The miss.** Gross margin needs gross profit, which is not in the table: it has to be derived first
(revenue minus cost of revenue). The model skipped that step and divided revenue by itself. This is
the model's typical weakness: questions whose quantity must be built from two rows before the ratio
(on the test set, accuracy falls from 65% overall to 35% on questions of three or more steps).
Reproduce with `python scripts/sample_case.py` (needs the merged model from `scripts/export_model.py`).
