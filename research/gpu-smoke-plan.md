# GPU integration and smoke gate

This planning record describes the initial integration checks and provisional parameters.
The completed attempts are documented in [the local GPU integration record](local-gpu-smoke.md)
and their run manifests. Hardware and dependency notes below refer to the pre-setup stage.

The initial probe found an RTX 3060 Laptop GPU with 6144 MiB VRAM and driver 596.47.
Memory fit and native-model compatibility were measured in the subsequent smoke runs.

## Next executable probe

```sh
uv run python -m tooluse.probe
# On a separately prepared GPU environment only:
python -m tooluse.probe --import-gpu
```

Do not run `uv sync --extra gpu`: that extra is deliberately absent until a GPU stack is
tested and locked. Select a Linux/free GPU runtime, record its image, GPU and CUDA driver,
then resolve Torch/Transformers/TRL/PEFT together. Save exact versions and a separate lock.
The Qwen model/tokenizer commit and chat-template hash remain unselected, not silently `main`.

## Required probes before calling any training run valid

1. Inspect actual installed GRPOTrainer/GRPOConfig APIs. Official TRL documentation checked
   2026-11-27 describes environment_factory and external dataset reset kwargs, with
   Transformers >=5.2.0. This is documentation evidence, not tested compatibility.
2. Download a pinned public Qwen revision into a separate cache after choosing the runtime.
   Verify tokenizer tool templates, call parsing and final-answer extraction. The current
   CPU JSON protocol is not yet wired to Qwen's native chat-template output.
3. Supply external task_id rows; each G=4 group must have identical world/task and independent
   state. Trace task IDs and identities through the actual trainer, not a stand-alone mock.
4. Capture every recognized request before dispatch so invalid names/arguments also charge
   N. Native Python signatures alone may reject calls before reaching the environment.
5. Bridge final completions and actual environment events to the shared scorer exactly once.
   Avoid returning the same reward through both get_reward and reward_funcs.
6. Check concrete policy-loss masks: assistant generation tokens included, tool response
   tokens excluded. Keep a short decoded token/mask diagnostic artifact.
7. Enforce per-request K independently of TRL's tool-turn limit; verify final-only opportunity,
   total generated token cap and total context behavior with exhaustion/invalid/parallel calls.
8. If native hooks cannot satisfy these gates, implement and test an explicit rollout adapter
   without changing the GRPO objective or quietly substituting another algorithm.

## Baseline and actual training

Use the 64-task pilot validation bank; report the single-lookup subgroup size. If its valid
call rate is below .80 or accuracy below .50, consider common train-only SFT. These thresholds
must be retained/frozen before seeing the baseline. Keep raw M0 and shared M0-SFT evidence.

Then run 5-10 actual optimizer steps: finite loss, nonzero gradients, LoRA tensor changes,
unchanged frozen base tensors, saved/reloaded adapter consistency, actual steps/rollouts/tokens,
peak VRAM and completion truncation. Record zero-variance GRPO groups. A successful import
or an oracle episode is not a smoke run.

Provisional LoRA r=16, alpha=32, dropout=0; q/k/v/o projections; G=4; lr=1e-5;
beta=.04; temperature=.8; K=8; completion allowance 1536. These are unvalidated settings.
Use bf16 only if supported; otherwise test fp16 with numerical checks. Avoid default vLLM.
Fit batch/group divisibility explicitly. Treat QLoRA or shorter sequences as documented
changes, shared across all conditions, and validate before formal freeze.

Pilot 20-50 steps measures throughput and memory. Estimate training plus evaluation from
those measurements with 25% contingency. Checkpoint/resume support and scheduler
wall-time limits must be accounted for when planning interrupted jobs.
