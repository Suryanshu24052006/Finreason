# Reward-hacking check (GRPO samples)

Reward calls: 120; sampled completions inspected: 24.

- Mean reward, first 10% of calls -> last 10%: 0.596 -> 0.677
- Invalid-program rate, first -> last: 0.010 -> 0.042
- Correct answers that are a one-step program copying a number from the question: 0.0%
- `greater` questions: 4 sampled, model said yes 4 times, gold yes 4 times
- Questions whose samples all got the same reward (no learning signal), first -> last: 0.583 -> 0.625
- Mean completion length (characters) by reward call: 1: 58, 51: 67, 101: 48
