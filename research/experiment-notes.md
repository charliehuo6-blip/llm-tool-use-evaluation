# Experiment notes

## 2026-11-27: local CPU implementation

Implemented core data/tools/budgets/scoring/rewards/logging, independent oracle validation,
model-independent rollout protocol, metric denominators, tests and scripted demo.
The first suite passed 24 tests. A subsequent formal-sized fixture exposed numeric-domain
saturation after near-duplicate filtering; widened the parameter ranges and added regression
coverage. See verification files for the final actual test run, not this historical count.

Data changes preceded the experiment freeze. The baseline used the 64-task validation
bank, with test tasks held back. The proposed primary duplicate endpoint was K=8.

Initial CPU development used Python 3.13.2 and dependencies resolved with uv. The core
targets Python 3.11-3.13. GPU dependencies and model weights were added in the later GPU phase.
The initial hardware probe identified an RTX 3060 Laptop with 6144 MiB VRAM.

## Remaining gates after the CPU phase (historical)

- Broader OOD templates/compositions/domains need design work if the full study claims them.
- Native Qwen/TRL integration, reward hooks, actual token masks and actual group identity
  are not tested by this CPU suite. Model input/token limits are contracts requiring adapters.
- No GRPO smoke, no SFT, no trained baseline or formal evaluation, no empirical results.
- No empirical plotting, 5-8 page report or v1.0 release yet.
- Formal data/PAP/model revision and GPU dependency lock remain unfrozen.
- GitHub CPU workflow is authored but has not run on GitHub.
- Native-model training readiness required a successful GRPO smoke run.

## 2026-11-27: CPU audit, statistics and preparation extension

Implemented replay validation for evaluation events and summaries; explicit observed/missing
coverage; paired cluster bootstrap; descriptive seed summaries; a CLI that rejects unlabeled
scripted input; checksum-verified candidate schedules and evaluation cohorts; and offline
GPU-stack preflight. Added a denial reason to new events and closed a post-termination
parse-error mutation path. Historical verification results are retained; publication
copies normalize local filesystem prefixes as described in experiments/README.md.

The first extension run passed 55 tests before schedule/preflight tests were added.
The `experiments/verification-local-02/` directory records the final actual suite result. Statistical tests
use clearly labeled scripted fixtures with known effects, not learned models. The local
preflight is expected to report missing Torch/TRL/Transformers/PEFT, not training readiness.

Primary estimands and reward coefficients are unchanged. All study plans remain draft.
Actual native trainer state identity, masks and reward hooks still require GPU integration.

## 2026-11-27: local GPU smoke

Installed a separate CUDA-enabled stack and downloaded a pinned Qwen2.5-1.5B revision
for the local GPU experiments.
Implemented strict native Qwen tool parsing and a supported TRL custom rollout adapter.
No installed library source was patched. GRPO loss and KL remain TRL implementations.

Attempt 01 completed one actual update but failed the five-step gate after a long timing
interruption. Its frozen-weight comparison also included different parameter sets because
TRL adds a reference adapter. Kept the original evidence and corrected the fingerprint
check to compare a fixed post-construction set in the next attempt.

Attempt 02 passed five steps with G=2, LoRA r=4 and a 128 generated-token cap. Nonzero
gradients, changed adapter tensors, unchanged frozen tensors, actual successful tool calls,
tool-token masks and exact save/reload were verified. CPU replay independently passed all
10 trajectories. See local-gpu-smoke.md for exact measurements and limitations.

Remaining: usable validation baseline, optional common SFT, formal training configuration
and data/PAP freeze, four-condition experiments, independent budget evaluation and report.
The general training/evaluation CLI remains pending; the local smoke is a separate entry point.

## Local baseline and SFT phase (2026-11-27)

Replaced the pending evaluation entry point with fixed offline K=8 greedy validation.
A first attempt failed before any episode because the installed Transformers template
API returned a mapping; explicit text rendering/tokenization fixed it without changing
prompts or scoring. Both attempts are retained.

Raw baseline completed 64/64 tasks with replay audit, scoring 15/64 overall and 4/13 on
single lookup. The predeclared <50% single-lookup accuracy gate triggered one SFT run:
128 unique training tasks, two epochs, 32 updates, LoRA rank 4, seed 42. Assistant-only
labels, frozen weights, nonzero gradients and exact saved-adapter reload were verified.

The saved adapter was evaluated on the same 64 validation tasks with identical evaluation
source and protocol hashes: 43/64 overall, 13/13 single lookup, but 0/13 two-lookup arithmetic.
There were 28 corrected tasks and zero regressions. This is one development seed, not a
formal study. The raw base remains available and formal test sets were not evaluated.
Full counts and resource measurements are in local-baseline.md and the run artifacts.
Remaining: multi-query readiness, common initialization/configuration/data/PAP freeze,
matched R1-R4 training and independent multi-budget test evaluation, report and release.

## Completed local single-seed pilot (2026-11-27)

The executed scope is `configs/local-pilot-v1.json`, not the larger draft study. Four 20-step G=2 runs completed from the same development SFT initialization, followed by 960 fresh test episodes under one shared evaluation engine. All training and held-out trajectories passed replay.

**No adapter parameters changed in R1, R2, R3, R4.** Optimizer steps ran, but these conditions did not produce effective learning. Their shared checkpoint cannot establish that reward designs are equivalent. See [learning-signal diagnostics](../reports/local-pilot-v1/learning_signal.json).

| Condition | ID @2 | ID @8 | OOD @8 | Adversarial @8 | ID calls @8 |
|---|---:|---:|---:|---:|---:|
| M0 | 30.0% | 45.0% | 40.0% | 20.0% | 1.10 |
| M0-SFT | 70.0% | 70.0% | 70.0% | 50.0% | 0.95 |
| R1 | 70.0% | 70.0% | 70.0% | 50.0% | 0.95 |
| R2 | 70.0% | 70.0% | 70.0% | 50.0% | 0.95 |
| R3 | 70.0% | 70.0% | 70.0% | 50.0% | 0.95 |
| R4 | 70.0% | 70.0% | 70.0% | 50.0% | 0.95 |

Results are exploratory. No unchanged condition was silently retried or retuned. The report preserves zero-variance groups and separates optimizer execution from parameter changes. The local release closes the software/pilot/report scope; multi-seed experiments and improved training-signal design remain future work.
