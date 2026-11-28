# Local GRPO recovery results

Post-v0.1.0 development diagnostic; seed 42; R1; no paid services. The original frozen pilot is unchanged.

| Run | G | Temperature | Steps | Reward-contrast groups | Nonzero-gradient steps | Changed adapter tensors | Peak allocated MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| grpo-recovery-01 | 8 | 1.4 | 6 | 4 | 6 | 224 | 4168.3 |
| grpo-recovery-control-01 | 8 | 1.0 | 2 | 1 | 2 | 224 | 3568.3 |
| grpo-recovery-control-02 | 2 | 1.4 | 2 | 0 | 0 | 0 | 3643.8 |

All three runs passed independent event/reward/mask replay and actual-advantage verification. Frozen base/reference weights were unchanged, and saved adapters reloaded exactly.

## First-group control

All first groups start from the same model, seed and prompt `train-00102`, before any updates. Observed terminal rewards:

- grpo-recovery-01: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0]
- grpo-recovery-control-01: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0]
- grpo-recovery-control-02: [1.0, 1.0]

These finite controls demonstrate what happened for this prompt and seed, not a general superiority claim for a temperature or group size. Later groups have different RNG consumption and possibly different learned policies.

## Development validation

Identical 64-task validation cohort and greedy merged-BF16 protocol: SFT 49/64; recovery 50/64. Fixed 1 tasks; regressed 0 tasks.

Fixed IDs: ['validation-00039']. Regressed IDs: [].

Parameter updates are established independently of whether greedy validation answers change. This short single-seed R1 run does not establish generalization gains or compare reward designs. No fresh test evaluation was used for tuning.

## Evidence and reproduction

- [Diagnosis and commands](../../research/grpo-recovery.md)
- [Machine-readable results](results.json)
- [Recovery training evidence](../../experiments/grpo-recovery-01/learning_signal.json)
- [Validation metrics](../../experiments/grpo-recovery-validation-01/validation-k8/metrics.json)

CPU verification: 79 tests passed; Ruff lint/format passed; original release replay remained intact (960 test + 160 training episodes).

## Smaller change: keep temperature at 1.0

G=8 at the original temperature also restored real gradients and changed adapter tensors. Its two-step adapter scored 51/64 on the same validation cohort, versus 49/64 for SFT; fixed 2, regressed 0.

For the next bounded training pilot, prefer keeping temperature=1.0 and increasing G to 8. The hotter recovery configuration is diagnostic evidence, not a recommended optimum. A larger experiment must still monitor zero-contrast groups and validate any claimed improvement.

- [Temperature-1 control validation](../../experiments/grpo-recovery-validation-control-01/validation-k8/metrics.json)
