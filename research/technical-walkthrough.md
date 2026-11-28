# Technical walkthrough

The diagnostic chain connects per-prompt rewards, recorded advantages, policy-loss
masks, gradients, checkpoint changes and held-out behavior. Each measurement tests
a different part of the training process.

## Reproduce the diagnostic chain

1. Run GRPO Doctor on the archived G=2 R1 run. Compare equal group rewards,
   zero gradients and the unchanged adapter. A completed job and scalar loss alone
   do not establish that parameters changed.
2. Derive group-normalized advantages for `[1, 1]` and `[1, 0]`, distinguishing
   sample from population standard deviation. Reward magnitude and within-group
   contrast are different quantities.
3. Trace one episode from generated tokens through tool execution and reward.
   Identify which tokens enter the policy loss and where gradients are measured.
4. Inspect the G=8 run's recorded advantages, gradients and parameter hashes.
   KL terms can contribute gradients even when reward advantages are zero;
   a group-average surrogate loss can cancel while its gradient does not.
5. Compare the frozen-policy sampling probe with the training runs. The probe
   holds parameters fixed and uses 10 distinct tasks with three sampling seeds.
   Nested G=2/4/8 prefixes are dependent, and increasing contrast is monotonic by
   construction; they are not independent trained models.
6. Compare held-out metrics, accounting for the small sample, single training seed
   and inactive R4 duplicate penalty. Parameter updates alone do not establish
   useful generalization or a causal reward-design effect.

## Extending the checks

A new diagnostic fixture should specify the expected result before execution and
exercise a distinct failure mechanism. A follow-up experiment should distinguish
competing explanations for a zero update and state what evidence would reject each.

The current results support a local debugging case study. They do not establish a
new GRPO algorithm, general reward-hacking detection, robust benchmark gains,
broad GPU portability or production readiness.
