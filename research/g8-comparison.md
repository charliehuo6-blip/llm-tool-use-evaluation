# Controlled local G=8 reward comparison

This is the second controlled local pilot, following v0.1.0 and the
[learning-signal recovery experiments](grpo-recovery.md). It keeps the temperature
at 1.0 and increases the group size to 8. No reward coefficients are changed.

## Frozen design

The machine-readable [freeze](../configs/local-g8-v2.json) was written before any
condition training or inference on the new test cohorts. It fingerprints training,
evaluation and core analysis sources as well as the initial checkpoint.

- Qwen2.5-1.5B-Instruct; original shared rank-8 SFT adapter.
- R1-R4 each run 20 optimizer steps, seed 42, G=8: 160 trajectories per condition,
  640 total. Per-device microbatch 1, gradient accumulation 8, LR 1e-5, beta 0.04.
  Each group samples eight responses to one prompt from the 128-task training bank;
  160 trajectories must not be interpreted as 160 independent training tasks.
- Matched prompt order, initialization, schedule and token/tool budgets. Sampling
  streams can diverge once policies produce different length trajectories.
- Fixed 512 generated tokens, 8 regular turns plus final opportunity, context 1536
  in training. Tool/environment tokens are excluded from the policy loss.
- Terminal rewards: R1=C; R2=C+0.08V; R3=C-0.03N; R4=C-0.03N-0.05D, using unchanged
  exact correctness, successful-call, charged-call and duplicate definitions.
- No interim test-score inspection or adaptive changes to training. All failures,
  equal-reward groups, zero-gradient steps and null effects remain in the evidence.

## Fresh evaluation cohorts

Exclude all task IDs in the v0.1.0 model evaluation, then select stratified cohorts
with seed 20261127: 20 ID, 20 wording-OOD, 10 adversarial tasks. These are new task
instances in the same synthetic bank, not newly invented domains or task families.
Development diagnostics used only training and validation tasks.

Run raw M0, shared M0-SFT and each new adapter separately on the exact same new
cohorts. ID budgets: 0,1,2,4,8; OOD/adversarial: 2,8. This produces 160 fresh
episodes per model, 960 total. Greedy inference uses the same merged-BF16,
batch-up-to-four engine and 2048-token context as v0.1.0.

Do not subtract percentages from the old release as if those were matched tasks.
Use the newly executed M0/SFT baselines and paired R2-R1, R3-R1 and R4-R3 contrasts.
Report accuracy, charged calls, successful duplicates, budget curves, resource use
and predetermined utility sensitivity. Template-cluster bootstrap intervals use
2000 replicates, seed 314159; these quantify limited task uncertainty for fixed
trained policies, not training-seed uncertainty. Raw condition rewards are on
different scales and must not be ranked as capability.

## Local execution and audit

Use the existing offline GPU environment described in [reproduction.md](reproduction.md).
Base weights, cached packages and adapter binaries remain local and ignored by Git.
From the repository root, with GPU Python and CPU plotting Python substituted:

```sh
python scripts/run_pilot.py --config configs/local-g8-v2.json --output experiments/local-g8-v2 --analysis-python PATH_TO_CPU_PYTHON --report reports/local-g8-v2
python scripts/check_release.py --config configs/local-g8-v2.json --runs experiments/local-g8-v2 --report reports/local-g8-v2
```

The driver sequences four independent training runs and their audits, then six
evaluations, then the six-figure report. Outputs refuse overwrites. Progress and
commands are retained in `pipeline.json`; each run retains trajectories, token
masks, actual TRL advantages, gradients, checkpoint fingerprints and console logs.
Use new output paths for reproduction. GPU arithmetic is not guaranteed bitwise
identical across environments.

Every condition must pass independent tool-event/reward/mask replay and agreement
between reconstructed and actual TRL advantages. The trainer checks immutable
base/reference weights and exact adapter save/reload. The final release audit
also checks cohort disjointness, matched schedules, resolved G/temperature, full
evaluation coverage and checkpoint-to-result provenance.

To regenerate the cohort selection and hyperparameters into a separate freeze:

```sh
python scripts/freeze_g8.py --previous configs/local-pilot-v1.json --output configs/NEW_G8_REPLICATION.json
```

This helper was added during execution and checked against the already frozen
design: task IDs, dataset digests, training settings, initialization and source
fingerprints matched exactly. It creates a new timestamped configuration; it does
not rewrite the original freeze. Secondary post-design reward-signal attribution
is produced by `scripts/analyze_g8_signal.py` and is labeled exploratory.

## Interpretation boundary

This is a controlled single-seed local comparison, not completion of the original
multi-seed research proposal. Sampling diversity fixes a diagnosed absence of
learning signal; it does not ensure improvement, reward hacking, or statistically
reliable reward-design effects. Differences require inspection of the raw traces.
The workstation is shared with interactive activity, so wall times are descriptive.
No cloud GPU, paid model API or remote training service is used.
