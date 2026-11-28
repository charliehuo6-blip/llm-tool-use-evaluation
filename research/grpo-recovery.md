# GRPO learning-signal diagnosis (post-v0.1.0 development)

This follow-up uses the local RTX 3060 Laptop and cached Qwen weights. It does not
replace the frozen v0.1.0 study or retune any of its reported test results. No paid
API or cloud compute is used. All optimization prompts are from the training bank.

**Completed:** increasing G from 2 to 8 while keeping temperature=1.0 restored
real updates in a two-step R1 control: 224 changed LoRA tensors, exact save/reload,
unchanged frozen weights, and 3,568 MiB peak allocated memory. Development validation
changed from 49/64 to 51/64 correct (two fixes, no regressions). The hotter six-step
run scored 50/64. These small runs establish recovery of updates, not a reliable
generalization gain or a fair comparison of temperature settings with equal budgets.
See [complete results and evidence](../reports/grpo-recovery-01/report.md).

## Why the original adapters did not change

Independent event/reward replay confirms that all 80 groups across R1-R4 had
identical terminal rewards within each group. The original R1 groups include both
all-correct and all-wrong answers. Different surface text did not imply different
correctness or tool costs. R2-R4 also had identical within-group tool counts, so
their extra reward terms provided no contrast either.
The four conditions shared a prompt schedule and seed; the 80 groups are not
80 independent prompt draws.

Installed TRL 1.19 computes group-relative advantages as
`(reward - group_mean) / (sample_std + 1e-4)`. Equal rewards therefore give exactly
zero advantage. Changing learning rate or turning off reward scaling cannot fix
the zero numerator. At initialization the trainable and frozen reference adapters
match exactly, so the KL penalty also has zero gradient; AdamW weight decay was
zero. Logged gradients and saved adapter tensors confirm the resulting no-op.

The original R1 token entropy had median 0.00646 nats over 20 logged steps (range
0.000674-0.45660). Together with 12/20 identical-text pairs, this supports limited
exploration from the confident SFT starting point. It does not prove the SFT model
is globally deterministic or that all tasks are solved. Two samples per prompt
were insufficient to encounter a useful reward contrast in this finite run.

See the [official TRL GRPO explanation](https://huggingface.co/docs/trl/main/en/grpo_trainer)
and the actual installed `trl/trainer/grpo_trainer.py` advantage computation.

## Recovery protocol

`tooluse.diagnose_grpo` instruments the original trainer without changing its frozen
source. A separate config checksums both original sources and the new diagnostic
entry point. The original reward function, SFT initialization, LoRA, learning rate,
KL coefficient, token limits and data seed remain in use. The new entry point
honors the config temperature (the original trainer used a literal 1.0) and records
the actual TRL advantages received by each loss microbatch.

- Recovery: R1, G=8, temperature=1.4, six optimizer steps, 48 sampled completions.
- Control 1: R1, G=8, temperature=1.0, two steps, 16 completions.
- Control 2: R1, G=2, temperature=1.4, two steps, four completions.
- Historical baseline: R1, G=2, temperature=1.0, 20 steps.

All start from the identical SFT adapter and seed 42. The first group is the same
prompt before any update, permitting a narrow sampling comparison. Later groups
can differ because RNG consumption and learned parameters change. These small
controls do not estimate each hyperparameter's average causal effect.

Microbatch size remains one; G samples are generated sequentially and gradients
are accumulated. Rewards are never invented, manually altered or selected by
rejecting unsuccessful groups. No test tasks are used for recovery development.
The saved adapter is evaluated on the existing 64-task development validation
bank with the original greedy merged-BF16 engine, compared with the recorded SFT
baseline. This is a development check, not a new held-out test result.
The temperature-1.0 control adapter is checked on that same validation bank too.

## Reproduction

Use the GPU environment and cached model paths described in
[the reproduction guide](reproduction.md), from the repository root:

```sh
python -m tooluse.diagnose_grpo --config configs/grpo-recovery-01.json --condition R1 --output experiments/grpo-recovery-01
python -m tooluse.learning_signal experiments/grpo-recovery-01 --output experiments/grpo-recovery-01/learning_signal.json
```

Outputs must be new directories/files. Run each control with its matching config
and a new output directory. `learning_signal` independently replays tool events,
terminal scores and token masks, reconstructs standardized advantages, and checks
them against the recorded TRL values (microbatches may be shuffled). The original
trainer additionally verifies frozen base/reference weights and exact adapter
save/reload. Nonzero gradient, nonzero parameter delta and validation performance
are separate checks; a near-zero scalar GRPO loss alone does not indicate failure.
