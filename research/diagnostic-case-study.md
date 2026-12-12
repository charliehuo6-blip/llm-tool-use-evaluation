# The GRPO run finished. The adapter did not change.

The useful result of this project is an inspectable debugging chain, with explicit
limits on what each measurement establishes. The work uses Qwen2.5-1.5B-Instruct,
a shared SFT LoRA adapter and native TRL GRPO, on one 6 GB RTX 3060 Laptop.
See the [technical walkthrough](technical-walkthrough.md) for the diagnostic chain
and the [loss-mask test](trl-loss-mask.md) for a case where two masks produced
the same loss but sent gradients to different tokens.

I went back to the [800 recorded trajectories](alignment/README.md) to check
where tool feedback begins and ends. In a separate analysis I [regrouped 240 answers from a fixed model](temperature-study.md)
to see how the number of mixed groups changes with a fixed sampling budget.

## The failure that a completed job concealed

The original four reward conditions each completed 20 optimizer steps. They passed
infrastructure checks, saved reloadable adapters and produced evaluation results.
But all four adapters were unchanged. All 80 sampled groups had equal rewards
within each group; all recorded gradient norms were zero.

The original gate checked execution and artifact integrity but did not require a
nonzero update. Its `passed` status is therefore not proof of learning. The project
retains that historical gate and adds explicit diagnostics rather than rewriting
the old evidence as if the check had existed originally.

This was not an invisible failure that required inventing a new metric. The
archived TRL 1.19 logs already contain `grad_norm`, `reward_std` and
`frac_reward_zero_std`; the original runs report zero gradient/standard deviation
and a zero-variance fraction of one. The engineering failure included not using
those existing signals to distinguish execution success from learning. Start with
[the native logs](../experiments/local-pilot-v1/train-R1/training_logs.json) before
adding instrumentation. The utility adds a coherent inspection/replay workflow;
it does not claim novelty for zero-variance detection.

Evidence: [old R1 diagnostic output](../reports/diagnostic-case-study/old-r1-doctor.json),
[original training records](../experiments/local-pilot-v1/train-R1/run_manifest.json),
[all-condition report](../reports/local-pilot-v1/report.md).

## Follow the signal, not just the loss curve

For the group-normalized reward term used here:

```text
A_i = (r_i - mean(r)) / (sample_std(r) + 1e-4)

r = [1, 1]  -> A = [0, 0]
r = [0, 1]  -> A is approximately [-0.707, +0.707]
```

A high absolute reward can still give no relative reward signal. Different texts
can receive identical rewards; counting unique completions alone is insufficient.
Conversely, at a policy ratio of one, the mean centered surrogate can be close to
zero while its parameter derivative is nonzero: token log-probability gradients
are not the same across trajectories. Scalar loss does not establish a zero update.

The diagnosis checks distinct layers:

1. Replay tool events and recompute terminal rewards from the synthetic task truth.
2. Reconstruct per-prompt reward groups; compare actual recorded TRL advantages
   when available. Original v0.1.0 runs did not record these actual tensors.
3. Check policy/environment token masks and record pre-optimizer gradient norms.
4. Compare trainable tensors, fingerprint frozen parameters, and verify exact
   adapter save/reload. Whole-run deltas are not per-step measurements.
5. Evaluate the saved model on fixed tasks separately from the training reward.

These checks narrow the explanation. They do not independently reproduce the GPU
forward pass, attest all provenance, or establish a new GRPO algorithm.

## The intervention and the remaining ambiguity

Development probes increased sampling diversity without changing the reward
coefficients. A G=8, temperature=1.0 control restored nonzero gradients and parameter
changes; G=2 at a higher temperature did not do so in its two sampled groups.
Those tiny development controls motivated a new frozen G=8 comparison, not a
general claim about the best temperature or group size.

In the subsequent four-condition comparison, every run had 20 nonzero-gradient
steps and 224 changed adapter tensors. R1-R4 had respectively 8, 7, 9 and 8 groups
with reward contrast out of 20. Equal-reward groups can still have gradients after
the policy moves because KL and other terms must be considered separately.

Evidence: [new R1 diagnostic output](../reports/diagnostic-case-study/new-r1-doctor.json),
[development controls](grpo-recovery.md), [frozen G=8 design](g8-comparison.md).

Changing G also changes sampled trajectories and subsequent training. Comparing
two evolving runs cannot completely isolate the initial sampling mechanism.
The fixed-policy follow-up below addresses that narrower question. It does not
replace multi-seed training or measure downstream capability improvement.

## Why this is not a benchmark victory

R2-R4 scored 70% versus SFT/R1's 65% on 20 ID tasks at budget 2, and 60% versus 50%
on 10 adversarial tasks at budget 8. Each difference is one extra correct task.
ID and wording-OOD accuracy at budget 8 and ID mean call counts did not improve.
For R2-R1 and R3-R1, the exploratory ID@2 interval is [0, 15] percentage points;
task bootstrap intervals do not quantify training-seed variability.

No successful duplicate calls occurred in any of the 640 training trajectories.
R4's extra duplicate penalty never activated. Different R3/R4 adapter hashes and
some different trajectories therefore do not demonstrate a duplicate-penalty
effect. The cause of their same-seed variability remains unisolated.

See [complete evaluation results](../reports/local-g8-v2/report.md) and
[secondary signal attribution](../experiments/local-g8-v2/signal-attribution.json).

## Fixed-policy follow-up: more contrast, at a higher token cost

The follow-up held the SFT model fixed and used 10 training prompts with three
sampling seeds each. Among the same 30 prompt/seed blocks, the first 2, 4 and 8
samples exposed R1 reward contrast in respectively **3, 5 and 8 blocks**. The
generated-token cost per informative block was **852, 1019 and 1268.75 tokens**.
This ratio rose about 49% from G=2 to G=8 in this sample; it is not an optimizer
efficiency measurement or a proof that G=2 is the best training configuration.

At G=8, 19 blocks were entirely correct, three entirely incorrect, and eight had
mixed correctness. Sampling more did not create a contrast in 22/30 blocks. This
additional descriptive breakdown is computed from the recorded R1 groups.

All 248 trajectories, including the extra repeat block, passed independent replay.
Full model parameter hashes matched before/after sampling. The first prompt/seed
repeat was token-identical. This limited repeat does not establish determinism
for other prompts, training, or the earlier R3/R4 runs.

![Fixed-policy sampling and token cost](../reports/diagnostic-case-study/fixed-policy-sampling.png)

The prefixes are nested: larger groups retain any contrast already found by
smaller prefixes. Their monotonic count is therefore built into the design. The
empirical contribution is the observed prevalence and cost in this fixed setting,
not a significance test of group-size superiority. Thirty blocks share ten tasks;
the three seeds are sampling seeds, not separately trained models. Do not compare
these proportions directly with the earlier evolving-policy runs: prompts, random
streams and policy states differ.

[Full results and reproduction](../reports/diagnostic-case-study/sampling-results.md) ·
[Frozen protocol](../configs/sampling-probe-v1.json) ·
[Raw group statistics](../experiments/sampling-probe-v1/analysis.json)

## Reusable output

[GRPO Doctor](grpo-doctor.md) accepts either archived experiment folders or a small
external JSONL schema. It separates absent reward contrast, mismatched advantages,
missing measurements, zero gradients and gradients without measured updates.
It reports investigation directions, not an automatic root-cause verdict.

The generic inspector stays in this repository until an external workload
demonstrates a useful extraction boundary. [External validation](external-validation.md)
is a plan, not evidence of users, a market, or commercial traction.
