# Questions I expect about FinReason, and my answers

**Why have the model write a program instead of the answer?**
Small models make arithmetic mistakes. With a program, the model only has to pick the right numbers
and steps; Python does the arithmetic. It also makes the answer checkable (each step is shown) and
gives RL an exact, cheap reward.

**Why GRPO and not PPO?**
PPO needs a value network (another model about as big as the policy) to estimate how good each
state is. GRPO samples several answers per question and uses the group's mean reward as the
baseline, so there is no value network: less memory, which matters on free GPUs. With a reward
that is just "right or wrong", the group baseline is a natural fit.

**What does the KL term do?**
It penalises the policy for drifting far from the SFT model. Without it, RL can find odd outputs
that score reward but lose the format or the language skills SFT taught. `beta` sets how strong the
pull back is.

**Why 0.1 reward for a valid but wrong program?**
Early on, most samples may be invalid. A small reward for "parseable and runs" gives a gradient
toward the right format, while staying far below the 1.0 for a correct answer so the model cannot
settle for valid-but-wrong.

**How did you check for reward hacking?**
I log samples during training and check: correct answers that are one-step copies of a number in
the question, the yes/no balance on comparison questions against gold, and whether output length
drifts, and how often all 4 samples for a question get the same reward. The report goes to
`results/reward_hacking.md` after the GRPO run.

**Why is the test set touched only once?**
Every choice (model, prompt, learning rate, epochs) is made on a validation split cut from train.
If I tuned on test, the reported number would be optimistic. Each final system is scored on test
once.

**How does McNemar's test work here?**
Both systems answer the same questions. Only the questions where they disagree carry information:
if one system is no better, those disagreements should split 50/50. McNemar's exact test is a
binomial test on that split. I also report a paired bootstrap CI on the accuracy difference.

**What does 4-bit quantization cost?**
Weights stored in 4 bits instead of 16 make the model about 4x smaller and faster on CPU, at some
loss of precision. I measured the accuracy drop directly instead of assuming it (`results/inference.md`).

**What would you do next?**
Retrieve the right page from a whole annual report (combining this with my FinSeek retriever),
test on TAT-QA without training on it, and try more GRPO steps or a larger group size.
