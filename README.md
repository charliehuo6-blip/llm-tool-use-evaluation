# LLM Tool-Use Evaluation

[![CPU tests](https://github.com/charliehuo6-blip/llm-tool-use-evaluation/actions/workflows/tests.yml/badge.svg)](https://github.com/charliehuo6-blip/llm-tool-use-evaluation/actions/workflows/tests.yml)

An auditable, local-GPU experiment in tool-use reward design with Qwen2.5-1.5B-Instruct,
LoRA and TRL GRPO. Built and run on an RTX 3060 Laptop (6 GB), with no paid APIs or cloud compute.

**v0.1.0: completed exploratory single-seed pilot.** The repository contains working
training/evaluation CLIs, actual model trajectories, replay audits, six figures and an
English technical report. The original larger, multi-seed study remains a roadmap.

## Result and scope

**No adapter parameters changed in R1, R2, R3, R4.** Optimizer steps ran, but these conditions did not produce effective learning. Their shared checkpoint cannot establish that reward designs are equivalent. See [learning-signal diagnostics](reports/local-pilot-v1/learning_signal.json).

| Condition | ID @2 | ID @8 | OOD @8 | Adversarial @8 | ID calls @8 |
|---|---:|---:|---:|---:|---:|
| M0 | 30.0% | 45.0% | 40.0% | 20.0% | 1.10 |
| M0-SFT | 70.0% | 70.0% | 70.0% | 50.0% | 0.95 |
| R1 | 70.0% | 70.0% | 70.0% | 50.0% | 0.95 |
| R2 | 70.0% | 70.0% | 70.0% | 50.0% | 0.95 |
| R3 | 70.0% | 70.0% | 70.0% | 50.0% | 0.95 |
| R4 | 70.0% | 70.0% | 70.0% | 50.0% | 0.95 |

ID and wording-OOD use 20 tasks each; adversarial uses 10. These small fixed cohorts are
subsets of the test bank. M0 is the raw base; M0-SFT is the common initialization; R1-R4
are the four completed GRPO runs. All conditions use the same merged-BF16 greedy
evaluation engine, with fresh trajectories at each budget.

The experiment contains 160 training rollouts and 960 test episodes: six conditions;
ID at K=0,1,2,4,8; OOD/adversarial at K=2,8. Each reward condition ran 20 optimizer steps,
G=2, seed 42. Configuration, source fingerprints, initialization and task cohorts were
frozen before condition training or test inference. No reward retuning followed test results.

[Technical report (PDF)](reports/local-pilot-v1/technical-report.pdf) ·
[Results and figures](reports/local-pilot-v1/report.md) ·
[Paired contrasts](reports/local-pilot-v1/paired_contrasts.json) ·
[Frozen configuration](configs/local-pilot-v1.json) ·
[Reproduction guide](research/reproduction.md)

![ID accuracy under tool budgets](reports/local-pilot-v1/02-budget-curves.png)

## Quick start: CPU verification

Python 3.11-3.13; install [uv](https://docs.astral.sh/uv/), then from the repository root:

```sh
uv sync --locked
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
uv run python scripts/check_release.py
```

The release audit checks frozen source hashes, every held-out episode by deterministic
event replay, training reward/group/mask accounting, checkpoint provenance and report
metrics. It needs no GPU, model weights, API keys or network after CPU dependencies are installed.
It verifies recorded evidence; it does not independently regenerate model outputs.

Generate a fresh synthetic task bank, run a scripted environment demonstration, or rebuild figures:

```sh
uv run python -m tooluse.generate_data --output data/generated/new-pilot
uv run python -m tooluse.demo --output experiments/local/demo.json
uv run python -m tooluse.report --runs experiments/local-pilot-v1 --config configs/local-pilot-v1.json --output reports/reproduced
```

Outputs refuse overwrites. Choose a new path when rerunning. The demonstration is scripted,
not an LLM result. The standard-library-only environment has no Torch dependency.

## GPU reproduction

Follow [the complete commands](research/reproduction.md) for a separate GPU environment,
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
training-seed uncertainty; identical unchanged checkpoints yield degenerate comparisons.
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

The public release uses normalized local paths in engineering logs and verification commands;
see [publication paths](experiments/README.md#publication-paths). Recorded experiment outputs,
source fingerprints and numerical results are unchanged. The release commit identifies this
publication snapshot.
