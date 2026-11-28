# LLM Tool-Use Evaluation

[![CPU tests](https://github.com/charliehuo6-blip/llm-tool-use-evaluation/actions/workflows/tests.yml/badge.svg)](https://github.com/charliehuo6-blip/llm-tool-use-evaluation/actions/workflows/tests.yml)

A research engineering case study: **a GRPO job can finish without changing its
adapter. How do you detect that, locate the missing signal, and verify a recovery?**

Actual Qwen2.5-1.5B / LoRA / TRL experiments on an RTX 3060 Laptop (6 GB), with
independent trace audits and no paid APIs or cloud GPUs. Includes a small CPU-only
[GRPO Doctor](research/grpo-doctor.md) utility for recorded group telemetry.

## Start with the failure and its evidence

| Observation | Original G=2 runs | G=8, temperature 1.0 runs |
|---|---:|---:|
| Groups with different sampled rewards | 0/80 | 32/80 |
| Nonzero-gradient steps | 0/80 | 80/80 |
| Changed adapter tensors per run | 0 | 224 |

Four reward conditions, 20 steps each. Gradients can include KL terms, so 80
nonzero gradients do not mean 80 reward-informative groups. These sequential
training runs do not isolate sampling size from the evolving policy.

Read the [technical case study](research/diagnostic-case-study.md), then verify
the old and new R1 records yourself (CPU only, after `uv sync --locked`):

```sh
uv run python -m tooluse.grpo_doctor --run experiments/local-pilot-v1/train-R1 --summary
uv run python -m tooluse.grpo_doctor --run experiments/local-g8-v2/train-R1 --summary
```

The [portable JSONL contract](research/grpo-doctor.md#bring-your-own-telemetry)
also accepts external telemetry. Missing measurements remain unknown. This is an
experimental inspector; no external adoption or production-readiness is claimed.

```mermaid
flowchart LR
    A[Per-prompt rewards] --> B[Actual advantages]
    B --> C[Policy token mask and gradients]
    C --> D[Parameter changes]
    D --> E[Held-out behavior]
```

Each arrow needs its own evidence. A low loss, a saved checkpoint, or a completed
optimizer loop alone is not proof of useful learning. See the
[technical walkthrough](research/technical-walkthrough.md).
TRL already logs reward variance and zero-variance fractions. The contribution here
is the inspectable debugging/replay workflow, not a novel detection metric.

**Fixed-policy follow-up:** on 10 train prompts and three sampling seeds, nested
G=2/4/8 prefixes exposed R1 reward contrast in 3/30, 5/30 and 8/30 blocks. Generated
tokens per informative block increased from 852 to about 1269. Larger G exposed
more contrast in this sample, at a higher measured token cost; it is not established
as an optimal training setting. [Results, figure and limitations](reports/diagnostic-case-study/sampling-results.md).
All 248 trajectories passed replay, and model parameters stayed unchanged as intended.

**Published v0.2.0 comparison:** R1-R4 each ran 20
optimizer steps from the same SFT initialization, with real parameter changes and
independent trajectory/advantage audits. This remains a single-seed local pilot;
the original larger multi-seed study is a roadmap.

## Results on new frozen task cohorts

| Model | ID @2 | ID @8 | OOD @8 | Adversarial @8 | ID calls @8 | ID duplicates @8 |
|---|---:|---:|---:|---:|---:|---:|
| M0 | 40.0% | 30.0% | 35.0% | 40.0% | 1.100 | 0.000 |
| M0-SFT | 65.0% | 70.0% | 65.0% | 50.0% | 0.900 | 0.000 |
| R1 | 65.0% | 70.0% | 65.0% | 50.0% | 0.900 | 0.000 |
| R2 | 70.0% | 70.0% | 65.0% | 60.0% | 0.900 | 0.000 |
| R3 | 70.0% | 70.0% | 65.0% | 60.0% | 0.900 | 0.000 |
| R4 | 70.0% | 70.0% | 65.0% | 60.0% | 0.900 | 0.000 |

ID and wording-OOD each use 20 tasks; adversarial uses 10. These task IDs are
disjoint from the v0.1.0 evaluation. Do not treat old/new percentages as paired
comparisons. All six models were evaluated afresh with the same greedy merged-BF16
engine: ID K=0,1,2,4,8; OOD/adversarial K=2,8; 160 episodes/model, 960 total.

R2-R4 each answer one more ID task correctly at K=2 and one more adversarial task
at K=8 than SFT/R1. ID and OOD accuracy at K=8 and ID call counts are unchanged.
For R2-R1 and R3-R1, the ID@2 difference is +5 percentage points, with an
exploratory 95% paired template-cluster interval of [0, 15] points. This small,
single-run observation does not establish a reliable reward-design advantage.

[Technical report](reports/local-g8-v2/technical-report.pdf) ·
[Results and figures](reports/local-g8-v2/report.md) ·
[Paired contrasts](reports/local-g8-v2/paired_contrasts.json) ·
[Frozen configuration](configs/local-g8-v2.json) ·
[Design and reproduction](research/g8-comparison.md)

![New-cohort ID accuracy under tool budgets](reports/local-g8-v2/02-budget-curves.png)

## Training evidence and interpretation

| Condition | Groups with reward contrast | Nonzero-gradient steps | Changed LoRA tensors |
|---|---:|---:|---:|
| R1 | 8/20 | 20/20 | 224 |
| R2 | 7/20 | 20/20 | 224 |
| R3 | 9/20 | 20/20 | 224 |
| R4 | 8/20 | 20/20 | 224 |

There are 640 sampled training trajectories, not 640 independent tasks: each step
samples eight responses to one prompt. The four runs share initialization, prompt
order, seed, optimizer schedule and limits. Gradients can include KL terms after
the policy changes, so nonzero-gradient counts differ from reward-contrast counts.

No successful duplicate calls occurred in the training traces. R4's additional
duplicate penalty was inactive, so this run cannot establish its effect. The
R3/R4 saved adapters and some sampled trajectories differ despite the shared seed;
the cause is not isolated here. Single-run differences must not be attributed to
an inactive penalty. Task bootstrap intervals also do not capture same-seed
numerical/run variability. Raw condition rewards are not comparable capability scores.

[Secondary reward-signal attribution](experiments/local-g8-v2/signal-attribution.json)
distinguishes advantage magnitude changes from actual changes in sampled reward
preferences. [Runtime notes](experiments/local-g8-v2/runtime-notes.json) document an
unexplained delay during R3; wall times are descriptive, not pure GPU benchmarks.

## Preserved earlier experiments

- [v0.1.0 pilot](reports/local-pilot-v1/report.md): G=2 yielded no adapter updates;
  all original trajectories and the original technical report are retained.
- [Recovery diagnosis](reports/grpo-recovery-01/report.md): G=8 restored updates;
  a two-step temperature-1 control changed validation from 49/64 to 51/64. This is
  development validation, not the test cohort in the table above.
- [Historical GPU smoke and development](research/local-gpu-smoke.md): earlier
  successful updates and failed engineering attempts remain available for inspection.

## Quick start: CPU verification

Python 3.11-3.13; install [uv](https://docs.astral.sh/uv/), then from the repository root:

```sh
uv sync --locked
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
uv run python scripts/check_release.py
uv run python scripts/check_release.py --config configs/local-g8-v2.json --runs experiments/local-g8-v2 --report reports/local-g8-v2
uv run python scripts/check_diagnostic_case.py
```

The release audit checks frozen source hashes, every held-out episode by deterministic
event replay, training reward/group/mask accounting, checkpoint provenance and report
metrics. It needs no GPU, model weights, API keys or network after CPU dependencies are installed.
It verifies recorded evidence; it does not independently regenerate model outputs.

Generate a fresh synthetic task bank, run a scripted environment demonstration, or rebuild figures:

```sh
uv run python -m tooluse.generate_data --output data/generated/new-pilot
uv run python -m tooluse.demo --output experiments/local/demo.json
uv run python -m tooluse.report --runs experiments/local-g8-v2 --config configs/local-g8-v2.json --output reports/reproduced
```

Outputs refuse overwrites. Choose a new path when rerunning. The demonstration is scripted,
not an LLM result. The standard-library-only environment has no Torch dependency.

## GPU reproduction

Follow [the G=8 design and commands](research/g8-comparison.md) and [GPU setup](research/reproduction.md) for a separate GPU environment,
the pinned public base model, common SFT warm-up, experiment freeze, four GRPO conditions
and evaluation. Local training uses no Hub networking after downloading the base once.
Base weights and adapter binaries are excluded from Git; their fingerprints and regeneration
instructions are included. Bitwise-identical GPU retraining across platforms is not guaranteed.

The exercised stack is Python 3.13.2, Torch 2.11.0+cu128, Transformers 5.24.1, TRL 1.19.0,
PEFT 0.22.0, Accelerate 1.16.0 and Datasets 5.2.0. CPU dependencies are pinned by `uv.lock`;
[the GPU snapshot](configs/gpu-local-windows-freeze.txt) records installed versions.
Only the local Windows/CUDA combination has been exercised for training. CPU CI does not
certify other GPU configurations.

## Environment and reward contract

For exact final correctness C, charged requests N, successful requests V and successful duplicates D:

| Condition | Terminal reward |
|---|---|
| R1 | C |
| R2 | C + 0.08 V |
| R3 | C - 0.03 N |
| R4 | C - 0.03 N - 0.05 D |

- Immutable synthetic lookup worlds and bounded Decimal arithmetic; no real payroll or internet tools.
- Every recognized request consumes a budget slot, including invalid/failed requests; denied requests do not.
- Duplicates repeat a previously successful normalized tool/argument pair in the same episode.
- Only questions, tool schemas and the response/budget protocol enter the initial prompt; private answers stay hidden.
- Policy loss masks exclude environment feedback. GRPO's loss and KL remain TRL implementations.
- Every rollout has uniform token/turn limits and a reserved final-answer opportunity. Observed failures remain in denominators.

The deterministic oracle validates the generator and supplies train-only SFT targets;
it is never substituted for the evaluated language model. Undefined ratios are JSON null.

## Evidence and limitations

The shared SFT used 128 unique training tasks over six epochs (768 exposures). It scored
49/64 on development validation, including 6/13 two-lookup arithmetic tasks despite successful
lookups on all 13. SFT selection used validation; test tasks were held back until the freeze.

One seed, 20 GRPO steps, small cohorts and few wording templates limit inference. OOD means
held-out wording, not unseen domains/compositions. Calculator-free SFT targets favor mental
arithmetic. Template-cluster bootstrap intervals describe limited task uncertainty, not
training-seed uncertainty. The unchanged v0.1.0 checkpoints cannot identify reward effects;
v0.2.0 has real updates but still only one run per condition.
Timings come from an interactively used workstation and are not exclusive-GPU benchmarks.
No evidence here establishes reward hacking or general efficiency improvements.

Earlier failed attempts, the successful gradient-changing GRPO smoke, and development
baselines remain in `experiments/`. See [smoke evidence](research/local-gpu-smoke.md),
[development history](research/local-baseline.md), [executed pilot plan](research/local-pilot-plan.md),
[experiment notes](research/experiment-notes.md) and [references](research/references.md).
The [original proposal](research/proposal.md) and [draft analysis plan](research/pre-analysis-plan.md)
describe future larger-study work, not completed experiments.

## License and citation

Original code and synthetic data: Apache-2.0. Upstream model and dependency licenses remain
their own; no base weights are redistributed. See [third-party attribution](THIRD_PARTY.md)
and [CITATION.cff](CITATION.cff).

Local filesystem prefixes in engineering logs and verification commands are normalized;
see [publication paths](experiments/README.md#publication-paths). Experimental measurements
and historical source fingerprints are retained.
