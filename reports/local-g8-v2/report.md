# Local single-seed pilot report

This is a compute-reduced pilot, not confirmation of the original multi-seed study.
All observed failures remain in denominators. The OOD axis is wording only.

| Model | ID @2 | ID @8 | OOD @8 | Adversarial @8 | ID calls @8 | ID duplicates @8 |
|---|---:|---:|---:|---:|---:|---:|
| M0 | 40.0% | 30.0% | 35.0% | 40.0% | 1.100 | 0.000 |
| M0-SFT | 65.0% | 70.0% | 65.0% | 50.0% | 0.900 | 0.000 |
| R1 | 65.0% | 70.0% | 65.0% | 50.0% | 0.900 | 0.000 |
| R2 | 70.0% | 70.0% | 65.0% | 60.0% | 0.900 | 0.000 |
| R3 | 70.0% | 70.0% | 65.0% | 60.0% | 0.900 | 0.000 |
| R4 | 70.0% | 70.0% | 65.0% | 60.0% | 0.900 | 0.000 |

## Training evidence

| Condition | Steps | Nonzero gradient steps | Changed adapter tensors |
|---|---:|---:|---:|
| R1 | 20 | 20 | 224 |
| R2 | 20 | 20 | 224 |
| R3 | 20 | 20 | 224 |
| R4 | 20 | 20 | 224 |

48/80 sampled groups had identical terminal rewards within the group. With G=8, equal returns give zero relative reward advantages. The saved diagnostics also distinguish identical text from different text with equal rewards; see learning_signal.json.

## Interpretation and limits

Paired template-cluster bootstrap contrasts are in paired_contrasts.json. Few templates and one training seed make intervals exploratory; they do not measure training-seed uncertainty. Small updates or null effects do not disprove the hypotheses. Raw training rewards have different scales and must not be compared as capability. Model inference uses merged BF16 adapters; rounding can differ from unmerged development runs.

All four conditions share the SFT checkpoint, prompt order and seed, optimizer schedule and rollout limits. Equal rollout counts need not mean equal compute. K=0 tasks requiring hidden records may be impossible; that is an intentional budget condition.

![01-training-rewards](01-training-rewards.png)

![02-budget-curves](02-budget-curves.png)

![03-family-resource-use](03-family-resource-use.png)

![04-split-comparison](04-split-comparison.png)

![05-accuracy-calls](05-accuracy-calls.png)

![06-utility](06-utility.png)

## New-cohort and training-signal interpretation

This G=8, temperature=1.0 comparison uses task IDs disjoint from the v0.1.0 test
evaluation. New M0/SFT baselines were executed; old percentages are not paired
baselines. All 640 training trajectories passed independent replay and actual-TRL
advantage checks.

No successful duplicate calls occurred in training, so R4's extra penalty was
inactive. R3 and R4 nevertheless have different adapter hashes and some different
trajectories; this observation does not isolate the cause of same-seed run
variability and cannot establish a duplicate-penalty effect. Inspect
[secondary signal attribution](../../experiments/local-g8-v2/signal-attribution.json),
which reports counterfactual scoring on each run's own fixed trajectories, not a
causal comparison of separately sampled policies.

[Runtime notes](../../experiments/local-g8-v2/runtime-notes.json) retain an unexplained
delay overlapping R3: a 112-token episode recorded about 832 seconds. Wall times
include this delay and must not be interpreted as exclusive GPU speed measurements.
