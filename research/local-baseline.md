# Local baseline validation protocol

This is a development readiness check, not a formal test or reward comparison.
The raw pinned Qwen2.5-1.5B-Instruct checkpoint is evaluated without the smoke adapter.

- Dataset: all 64 pilot validation tasks, seed 20261127; no test-set inference.
- Greedy decoding, seed 42, batch 1, BF16, local RTX 3060 Laptop.
- K=8; 512 generated tokens total; at most 128 per turn; 64 reserved for a final
  opportunity; four regular turns plus one final-only turn; 2048-token context limit.
- Original smoke system prompt and strict tool/final parser; failed episodes retained.
- Family B is the primary single-lookup subgroup (13 tasks). The SFT gate triggers if
  fewer than 80% of these tasks make any schema-valid lookup or accuracy is below 50%.
  Valid lookup is not necessarily successful lookup; both counts are reported. These
  are task-level coverage rates, distinct from valid requests / charged requests.
- Protocol, source and checkpoint hashes are recorded before the first generation.
  Every completed episode is appended to JSONL; bundle audit independently replays tools.

Run in the separately installed GPU environment with local weights:

```sh
python -m tooluse.evaluate --checkpoint LOCAL_MODEL_DIRECTORY \
  --data data/generated/pilot-baseline --output experiments/NEW_BASELINE_RUN
```

The interface currently supports this fixed validation configuration only, not the full
multi-budget study. Existing output directories are rejected. Infrastructure interruption
is explicit missing coverage; it must not be reported as model accuracy.

Attempt `local-baseline-01` failed before completing any episode due to the installed
Transformers chat-template return type. The runner now renders text and explicitly encodes
it, as in the already tested smoke. Failed attempt evidence is retained.

## Conditional local SFT pilot

If the predefined gate triggers, `scripts/local_sft.py` starts from the original base
checkpoint, not the R2 smoke adapter. It requires complete replay-audited baseline coverage.
This small local pilot uses all 128 unique training tasks for two epochs (256 example
exposures, not 256 distinct tasks), LoRA rank 4, learning rate 5e-5, seed 42, batch 1 with
8-step accumulation, BF16 and gradient checkpointing. That gives 32 optimizer steps.
It is a compute-reduced development setting, below the suggested 200-500 unique examples.

Oracle actions/answers are legitimate supervised training targets here; they are never
reported as model evaluation. Labels cover assistant tool calls and final answers only.
Prompt/tool-result tokens use -100, and actual TRL collator output is checked before training.
The script verifies nonzero finite gradient norms, changed adapter tensors, unchanged frozen
weights and exact adapter reload. Capability still requires a separate model evaluation.

After SFT, `scripts/evaluate_sft.py` loads the saved adapter onto the original base and
regenerates the same 64 validation trajectories. It refuses a changed evaluation source
or protocol hash. Before/after values are descriptive development results from one SFT
seed; validation is not held-out confirmation of the study hypotheses.

## Completed raw baseline: local-baseline-02

All 64 tasks completed; independent event replay passed with zero missing tasks.
Overall accuracy was 15/64 (23.4375%). Family B successfully looked up the required
record on 13/13 tasks but answered correctly on only 4/13 (30.7692%). The predefined
accuracy threshold therefore triggered SFT. There were 38 final-answer terminations
and 26 exhausted final opportunities. All failures remain in the denominator.

| Family | Correct / tasks |
|---|---:|
| A: visible comparison | 3/13 |
| B: single lookup | 4/13 |
| C: visible arithmetic | 8/13 |
| D: two lookups and arithmetic | 0/13 |
| E: distractors | 0/12 |

These are observations under this strict output protocol, not general Qwen benchmark
claims. A recurring D error was requesting a nonexistent `weekly_pay` field rather
than retrieving the hours and rate named in the question. Tool-call validity alone
would conceal this execution failure.

## Completed SFT: local-sft-01

The one prescribed SFT run completed all 32 optimizer steps in 175.074 training seconds.
All 224 adapter tensors changed, every logged gradient norm was finite and positive,
and frozen parameter hashes were identical before and after training. The saved adapter
reloaded exactly. TRL's actual collator preserved the provided labels. Peak PyTorch
allocated CUDA memory was 3522.546 MiB (driver-level usage was higher due to caching and
other CUDA allocations). Final training loss is not validation accuracy.

SFT target policy: minimum required record lookups, then the oracle's arithmetic/comparison
answer; no calculator demonstrations. This is a shared starting-policy choice, not neutral
coverage of every possible tool strategy. Any later reward comparison must use the same
initialization, and should not attribute effects of this warm-up to a reward condition.

## Reproduction commands

Use the GPU environment documented in `local-gpu-smoke.md`, the pinned local base
weights, and new output directories. The CPU `uv.lock` does not install the GPU stack.
Run commands from the repository root:

```sh
python scripts/local_sft.py --checkpoint LOCAL_MODEL_DIRECTORY --data data/generated/pilot-baseline --baseline experiments/local-baseline-02 --output experiments/NEW_SFT_RUN
python scripts/evaluate_sft.py --checkpoint LOCAL_MODEL_DIRECTORY --data data/generated/pilot-baseline --baseline experiments/local-baseline-02 --sft experiments/NEW_SFT_RUN --output experiments/NEW_SFT_VALIDATION
```


## Completed SFT validation: local-sft-validation-01

All 64 tasks completed and passed independent event replay. Evaluation source,
protocol, dataset and initial base checkpoint matched the raw baseline.

| Cohort | Raw baseline | After SFT |
|---|---:|---:|
| Overall | 15/64 | 43/64 |
| A | 3/13 | 11/13 |
| B | 4/13 | 13/13 |
| C | 8/13 | 13/13 |
| D | 0/13 | 0/13 |
| E | 0/12 | 6/12 |

Paired outcomes: 28 corrected, 0 regressed.

| Resource count | Raw baseline | After SFT |
|---|---:|---:|
| calls | 65 | 57 |
| generated_tokens | 10267 | 5897 |
| cumulative_input_tokens | 149644 | 80407 |
| episode_wall_seconds | 583.991 | 916.501 |

Runtime sums episode wall time and excludes loading. The SFT adapter is unmerged,
so its extra inference operations affect runtime. These are descriptive validation
observations; neither formal test generalization nor reward-condition effects follow.

## Decision after this local phase

The single-lookup readiness gate is now satisfied (13/13 correct), but two-lookup
arithmetic remains 0/13 and distractors score only 6/12. Treat this SFT checkpoint as a
development candidate, not the formally frozen common initialization. Next work should
address multi-query behavior using training data, then freeze one shared starting checkpoint
and reference policy before matched R1-R4 pilots. Formal tests remain unevaluated.

The final CPU verification snapshot is `experiments/verification-local-05/`: 72 tests,
Ruff lint/format checks and the existing verification pipeline passed. No paid API/cloud
service was used. No public release was performed in this phase.

## Stronger shared SFT candidate: development-sft-02

Before the condition/test freeze, a second development candidate used the same 128 unique
training tasks, rank 8, learning rate 2e-4 and six epochs: 96 optimizer steps and 768
example exposures. All 224 adapter tensors changed; frozen-weight and save/reload checks
passed. Training took 670.311 seconds and peaked at 3543.326 MiB allocated CUDA memory.
No paid compute was used.

The new batched, merged-BF16 validation engine scored 49/64 (76.56%): A 13/13, B 13/13,
C 8/13, D 6/13, E 9/12. All 13 D tasks executed both required lookups successfully;
arithmetic remained a bottleneck. Because inference merging, batching and turn limits
changed, this is not a controlled comparison against the earlier 43/64 result.
The raw and SFT baselines in the frozen pilot are reevaluated using the same new engine.

This candidate was selected as the common R1-R4 initialization. The SFT adapter SHA-256 is
`62e2c0dc0ff18ade1cb1faeded6867ed2db5768a6d41c83630048fba5fe97bb3`.
Its validation artifacts are in `experiments/development-sft-validation-02`; pilot scope
and the pre-test freeze are documented in `local-pilot-plan.md` and
`../configs/local-pilot-v1.json`. Earlier "remaining" statements above describe their
historical phase, not the current release status.
