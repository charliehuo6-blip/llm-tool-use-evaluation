# Audited analysis and preparation interfaces

These CPU utilities are implemented and tested. They do not train or evaluate a model.

## Candidate matched schedules

```sh
uv run python -m tooluse.generate_data --output data/generated/pilot-next
uv run python -m tooluse.prepare --data data/generated/pilot-next \
  --prompt-groups 1000 --output experiments/local/candidate-schedule.json
```

The preparer verifies every data file hash, split, count and duplicate/world checks.
It uses separate deterministic RNG namespaces for prompt order and evaluation selection.
For each training seed, one schedule is shared by R1-R4. Sampling balances family/difficulty
strata and reshuffles a stratum only when depleted. Each prompt group identifies one task
and G=4 generations; the actual trainer must still prove that it obeys this schedule.

The budget-curve cohorts contain up to 100 ID, 100 OOD and 40 adversarial task IDs, with a
semantic digest of their full task records. Full-set budgets remain K=2,8. This utility
produces **candidates**, not a preregistration or a formal freeze. Creating IDs is not opening
model test outcomes. Review and freeze the final schedule after the GPU pilot.

## Evaluation bundle contract

One JSON bundle covers one condition, training seed, evaluation seed, split and budget.
Required metadata:

- `kind`: `model_evaluation` or `scripted_test_fixture`;
- `condition`: R1-R4, M0 or M0-SFT;
- `run_id`, `training_seed`, `evaluation_seed`, `split`, `budget`;
- `dataset_sha256`: `tooluse.audit.task_digest(selected_tasks)`, distinct from file-byte hashes;
- `protocol_sha256`: hash of the frozen decoding/tool/termination/scoring configuration;
- `initial_checkpoint_sha256`: actual common starting checkpoint digest;
- `checkpoint_sha256`: actual evaluated checkpoint digest;
- `episodes`: objects containing `summary` and `events` from the environment;
- `missing`: explicit `{task_id, reason}` objects for infrastructure-unexecuted tasks.

Model episode summaries also require actual `model_generated_tokens`,
`prompt_and_tool_tokens`, `peak_context_tokens` and `elapsed_ms`. No default costs are invented.
Use training_seed=0 for a fixed non-trained baseline and document that convention in its run
manifest. Learned-condition paired contrasts use the actual matched training seeds.

Each selected task must occur exactly once as observed or missing. Observation failures
remain observed and incorrect. Missing tasks are reported separately; the main comparison
refuses incomplete coverage instead of silently taking an intersection or imputing failures.
Complete missing episodes under the frozen retry rule before combining a final bundle.

The auditor replays all normalized tool operations against the supplied world, recomputes
duplicates, budget transitions, correctness and all reward values, and checks summary fields.
Denials include an explicit budget-exhausted or final-only reason. Historical Phase-1 demo
logs predate this field; they remain historical evidence rather than current analysis inputs.
Replay verifies environment consistency; it cannot prove model authorship, tokenization,
the chronological validity of the final-only phase or the policy-loss mask from events alone.
Those checks require the actual model transcript/token logs and GPU integration gate.

## Paired comparison

```sh
uv run python -m tooluse.analyze --tasks selected-tasks.jsonl \
  --treatment r2-seed42-k8.json --control r1-seed42-k8.json \
  --output experiments/local/r2-minus-r1-seed42-k8.json
```

The CLI requires matching data, protocol, initial checkpoint, seed, split, budget and
provenance kinds. It audits both bundles first. Output refuses overwrites. To exercise it
on explicitly scripted test fixtures, add `--allow-scripted-fixtures`; the output retains
that label. Do not present such outputs as research findings.

Effects are treatment minus control, in accuracy percentage points or calls/task. Template
clusters are sampled with replacement, keeping both conditions paired and all tasks in a
sampled cluster together. The task-weighted mean is recomputed per resample, including with
unequal cluster sizes. The default is 2000 resamples, seed 314159, a 95% percentile interval
with linear quantile interpolation. One cluster yields null CI; few clusters yield a warning.
Optional task bootstrap is explicitly exploratory. This implements the draft PAP and is
not a claim of reliable asymptotic coverage for very small template counts.

`summarize_seeds` reports each contrast's seed count, mean and range. It does not pool task
intervals into a training-seed interval, and rejects mixed datasets or protocols.

## Offline GPU-stack preflight

```sh
uv run python -m tooluse.preflight --output experiments/local/gpu-preflight.json
```

This records installed versions, imports, CUDA availability and native GRPO API parameters;
it downloads no model or package. Exit 2 means prerequisites are missing. Even exit 0 only
permits template/rollout probes; it never certifies training. Local dependencies remain CPU-only.
