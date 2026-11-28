# Local GPU integration record

This is an engineering smoke using actual Qwen generations and TRL optimizer updates,
not a four-condition study, held-out evaluation, or evidence for the research hypotheses.

## Environment

Windows, Python 3.13.2, RTX 3060 Laptop (6144 MiB), driver 596.47. The isolated GPU
environment is separate from `.venv` and the CPU lock. Package snapshot:
`configs/gpu-local-windows-freeze.txt`. Key versions: Torch 2.11.0+cu128, Transformers
5.24.1, TRL 1.19.0, PEFT 0.22.0, Accelerate 1.16.0 and Datasets 5.2.0.

Pinned base/tokenizer: Qwen/Qwen2.5-1.5B-Instruct at
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. The base weights are cached outside this
repository, not vendored. Download and template SHA-256 values are in each run manifest.
All model execution uses local files with Hub/dataset networking disabled. No paid API,
cloud GPU, credit allocation or account publication is involved.

## Integration choice

TRL 1.19.0's native tool loop rejects unknown tool names before dispatching them into the
custom environment; its turn limit is not this project's request budget. The smoke therefore
uses TRL's supported experimental `rollout_func` with `env_mask`, preserving TRL's GRPO loss,
KL coefficient .04 and optimizer. It does not patch installed library files or replace GRPO
with SFT. Actual sampled Qwen tool calls are parsed and executed through the CPU environment.

Every generated token stays in the trajectory with mask=1. Inserted tool responses, error
feedback and chat delimiters get mask=0. The trainer subclass checks the mask inside the
actual loss computation and then calls TRL's original implementation. Task groups are
verified at the actual rollout boundary; every episode gets a fresh environment. Terminal
reward is returned only by one trainer reward function, using the shared C/N/V/D scorer.

The smoke uses R2 and train-only synthetic lookup/multi-step tasks. LoRA r=4, alpha=8
on q/k/v/o projections is deliberately smaller than the proposed formal r=16. BF16 is
supported and used, with activation checkpointing and one training sample per microbatch.
Formal configurations, baseline/SFT decisions and test sets remain unfrozen.

## Attempts (retain failures)

- `experiments/local-gpu-smoke-01`: planned five steps, completed one; four real rollouts,
  nonzero gradient, 112 changed adapter tensors and exact adapter reload. Peak allocated
  memory 3676.25 MiB. Elapsed time was 3729 seconds, including an unexplained long first
  rollout interval coinciding with a tool-host connection failure. The step-boundary time
  limit stopped training. Do not interpret this elapsed time as steady-state throughput.
  Status remains `failed_evidence_gate`.
- That first attempt's frozen-weight fingerprints compared different parameter sets: TRL
  adds a frozen `ref` adapter when given an existing PEFT model. This is an instrumentation
  bug, not proof of base-weight modification. The next attempt snapshots a fixed frozen
  parameter-name set after trainer construction and requires exact before/after hash equality.
- `experiments/local-gpu-smoke-02`: reduced G=2, generated-token cap=128, dynamic KV cache,
  compilation explicitly disabled, five planned steps. See its manifest for actual status.
  Per-turn and per-episode timing is now recorded. These are feasibility adjustments, not
  selected research hyperparameters or a claim that a larger workload fits.

The second attempt **passed**: 5 optimizer steps, 10 actual rollouts, 1120 model-generated
tokens, 1098 environment-context tokens excluded from policy loss, nonzero gradients,
224 changed adapter tensors, exact frozen-parameter hash agreement and exact adapter reload.
Peak allocated CUDA memory was 3623.99 MiB (3.54 GiB); total measured duration 448.90 seconds,
of which trainer runtime was 416.7 seconds. One generation turn remained unusually slow;
do not extrapolate a full-study compute budget from this run.

Independent CPU replay verified all 10 trajectories, their shared scoring, all five task
groups and token-mask accounting (`independent_replay.json`). The local process exited and
GPU memory returned to zero. The binary adapter is about 4.4 MB and remains Git-ignored.

Only two tool calls succeeded in these short smoke trajectories. Many episodes failed or
were truncated. This is sufficient for exercising the optimizer/masking pipeline, not for
claiming useful tool-use competence, improved accuracy or reward hacking. A proper validation
baseline and possibly common train-only SFT must precede any comparative study.

## Re-run in the isolated GPU environment

From the repository root, with the pinned model already present and GPU Python selected:

```sh
python scripts/local_gpu_smoke.py --model-path <local-pinned-model-directory> \
  --output experiments/local-gpu-smoke-new --steps 5 --group-size 2 --model-tokens 128
```

The output directory must be new. The script verifies downloaded file hashes, uses train
tasks only, and saves actual trajectories, masks, logs, config, adapter and manifest. The
900-second cutoff is checked at optimizer-step boundaries; it is not an OS-level kill limit.
Do not start concurrent model processes on the 6 GB device.

Pass criteria: all requested steps, finite loss, nonzero gradients, changed LoRA tensors,
unchanged fixed-set frozen tensors, exact saved/reloaded adapter tensors, successful actual
tool calls, matching reward-call/episode counts, and excluded environment tokens in loss.
A passing engineering smoke does not establish baseline quality or formal study readiness.
