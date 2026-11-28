# GRPO Doctor: inspect the learning-signal chain

A small CPU-only telemetry inspector, implemented inside this research repository.
It has no Torch dependency, sends no data anywhere, and does not run a model.
It is an experimental utility, not a production monitoring service or a validated
diagnostic product. No external users or integrations are claimed.

The exercised TRL 1.19 stack already logs reward standard deviation and
`frac_reward_zero_std`, as shown in the archived training logs. Inspect these
native metrics first. This utility combines explicit telemetry, missing-measurement
handling and this repository's replay adapter; it does not invent those metrics
or establish an advantage over existing monitoring tools.

The [portability smoke record](../reports/diagnostic-case-study/portable-smoke.json)
documents a local wheel installed offline with no dependencies in a separate
Python 3.13 environment, with neither Torch nor Transformers installed. It tests
synthetic telemetry from outside the repository, not another team's training run.

## Try it on recorded model runs

From the repository root after `uv sync --locked`:

```sh
uv run python -m tooluse.grpo_doctor --run experiments/local-pilot-v1/train-R1 --summary
uv run python -m tooluse.grpo_doctor --run experiments/local-g8-v2/train-R1 --summary
```

The first run reports 20/20 groups without reward contrast, zero measured gradient
steps, and zero changed adapter tensors over the run. The second reports 8/20
groups with reward contrast, 20 nonzero-gradient steps, and 224 changed tensors.
Twelve equal-reward groups in the second run still have gradients: other loss
terms can contribute after the policy changes. These are different measurements.

`--run` first invokes the repository's independent event/reward/group/mask replay.
Actual TRL advantages are verified when recorded. Old runs without them retain
`actual_advantages_verified: false`. The CPU audit verifies recorded artifacts;
it does not rerun GPU inference or independently attest checkpoint execution.

## Bring your own telemetry

Try the explicitly synthetic schema examples first:

```sh
uv run python -m tooluse.grpo_doctor --input examples/grpo-doctor/groups.jsonl --summary
```

These cover absent reward contrast, a gradient without an update, and a zero
scalar loss with a nonzero measured update. They are fixtures, not model results.

Use `--input groups.jsonl`. Each line describes one complete sampling group of
responses to the same prompt at the same policy state. Combining several prompts,
incomplete microbatches, or different checkpoints invalidates the interpretation.

```json
{"schema_version":1,"run_id":"example","group_id":"step-0","rewards":[1,1],"gradient_norm":0.0,"max_parameter_delta":0.0,"generated_tokens":[40,42]}
```

This example is synthetic schema documentation, not an additional experiment.
Save it locally, then run:

```sh
uv run python -m tooluse.grpo_doctor --input groups.jsonl
```

| Field | Contract |
|---|---|
| `schema_version` | Integer 1 |
| `run_id`, `group_id` | Nonempty strings; pair unique in the input |
| `rewards` | At least two finite, already-aggregated scalar rewards from one prompt |
| `gradient_norm` | Optional nonnegative finite norm after backward, before optimizer step |
| `max_parameter_delta` | Optional maximum absolute delta over the same trainable tensors immediately before/after the corresponding update |
| `generated_tokens` | Optional nonnegative integer per reward; model output only |
| `loss` | Optional finite scalar; never used to infer whether learning occurred |
| `advantages` | Optional complete group of actual advantages; comparison is order-independent |
| `advantage_normalization` | Required with advantages: `sample_std_eps_1e-4` |

Omitted or null measurements are **unknown**, never zero. Start/end checkpoint
comparison over a whole run is not a per-step measurement: `--run` keeps this
separate in `run_evidence`. External JSONL is self-reported and is not replay-audited.

The declared advantage formula is `(reward - group_mean) / (sample_std + 1e-4)`.
Other normalizations and GRPO variants require an explicit adapter; they must not
be silently treated as this formula. Tolerance for this portable float comparison
is 1e-5 absolute/relative. The archived experiment auditor keeps its original
stricter tolerance unchanged. Matching a multiset does not verify sample alignment.

## Interpret findings

| Observation | What to inspect next |
|---|---|
| No reward contrast | Per-prompt success/failure mix, saturated rewards, sampling diversity |
| Advantage mismatch | Group reconstruction, reward aggregation, normalization and capture timing |
| Contrast but zero gradient | Loss masks, graph connectivity, trainable parameters, capture timing |
| Gradient but no measured update | Optimizer membership, skipped steps, learning rate, numerical precision |
| Gradient with equal rewards | KL or other objective terms; do not call it reward-driven improvement |
| Parameters changed | Held-out behavior still needs separate evaluation |

These are investigation directions, not automatic root-cause proofs. Successful
execution returns JSON even when findings are present; malformed input fails.
Use `--output NEW_PATH.json` to retain a report without overwriting an earlier one.

## Scope and extraction decision

The generic JSONL inspector can be reused now. The `--run` replay adapter and
sampling study still depend on this repository's tool environment. Keep them
together until an external workload demonstrates which interfaces are useful.
A separate package/repository should follow evidence of reuse, not precede it.
