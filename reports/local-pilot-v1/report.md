# Local single-seed pilot report

This is a compute-reduced pilot, not confirmation of the original multi-seed study.
All observed failures remain in denominators. The OOD axis is wording only.

| Model | ID @2 | ID @8 | OOD @8 | Adversarial @8 | ID calls @8 | ID duplicates @8 |
|---|---:|---:|---:|---:|---:|---:|
| M0 | 30.0% | 45.0% | 40.0% | 20.0% | 1.100 | 0.050 |
| M0-SFT | 70.0% | 70.0% | 70.0% | 50.0% | 0.950 | 0.000 |
| R1 | 70.0% | 70.0% | 70.0% | 50.0% | 0.950 | 0.000 |
| R2 | 70.0% | 70.0% | 70.0% | 50.0% | 0.950 | 0.000 |
| R3 | 70.0% | 70.0% | 70.0% | 50.0% | 0.950 | 0.000 |
| R4 | 70.0% | 70.0% | 70.0% | 50.0% | 0.950 | 0.000 |

## Training evidence

| Condition | Steps | Nonzero gradient steps | Changed adapter tensors |
|---|---:|---:|---:|
| R1 | 20 | 0 | 0 |
| R2 | 20 | 0 | 0 |
| R3 | 20 | 0 | 0 |
| R4 | 20 | 0 | 0 |

80/80 sampled groups had identical terminal rewards within the group. With G=2, equal returns give zero relative reward advantages. The saved diagnostics also distinguish identical text from different text with equal rewards; see learning_signal.json.

## Interpretation and limits

**No adapter parameters changed in R1, R2, R3, R4.** Executed optimizer steps are not evidence of effective learning. Inspect group reward variance and gradient logs: unchanged checkpoints cannot identify the effects of learning under alternative reward definitions. Identical evaluation outcomes therefore do not establish reward equivalence.

Paired template-cluster bootstrap contrasts are in paired_contrasts.json. Few templates and one training seed make intervals exploratory; they do not measure training-seed uncertainty. Small updates or null effects do not disprove the hypotheses. Raw training rewards have different scales and must not be compared as capability. Model inference uses merged BF16 adapters; rounding can differ from unmerged development runs.

All four conditions share the SFT checkpoint, prompt order and seed, optimizer schedule and rollout limits. Equal rollout counts need not mean equal compute. K=0 tasks requiring hidden records may be impossible; that is an intentional budget condition.

![01-training-rewards](01-training-rewards.png)

![02-budget-curves](02-budget-curves.png)

![03-family-resource-use](03-family-resource-use.png)

![04-split-comparison](04-split-comparison.png)

![05-accuracy-calls](05-accuracy-calls.png)

![06-utility](06-utility.png)
