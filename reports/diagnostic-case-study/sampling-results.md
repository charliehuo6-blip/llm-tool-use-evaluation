# Fixed-policy sampling follow-up

This diagnostic reuses the archived training rollout with an unchanged SFT adapter
in a standalone, unmerged-model generation context, not a new TRL training run.
No optimizer, backward pass or held-out test inference was performed. It samples
10 training prompts (two per task family), three sampling seeds, eight responses
each. An additional eight responses repeat the first prompt/seed block.

Seed labels 42, 123 and 2027 select prompt-specific RNG streams derived by SHA-256
from the label and task ID. Exact effective seeds are saved per block. This avoids
making one prompt's stream depend on the generation length of earlier prompts.

The config, source hashes, task IDs, seeds, endpoints and repeat check were frozen
before generation. Existing SFT training had already seen these tasks. This is a
measurement of sampled reward contrast, not a new capability benchmark.

| Reward | G | Informative blocks / 30 | Generated tokens in prefixes | Tokens / informative block |
|---|---:|---:|---:|---:|
| R1 | 2 | 3/30 | 2556 | 852.0 |
| R1 | 4 | 5/30 | 5095 | 1019.0 |
| R1 | 8 | 8/30 | 10150 | 1268.8 |
| R2 | 2 | 4/30 | 2556 | 639.0 |
| R2 | 4 | 5/30 | 5095 | 1019.0 |
| R2 | 8 | 8/30 | 10150 | 1268.8 |
| R3 | 2 | 4/30 | 2556 | 639.0 |
| R3 | 4 | 5/30 | 5095 | 1019.0 |
| R3 | 8 | 8/30 | 10150 | 1268.8 |
| R4 | 2 | 4/30 | 2556 | 639.0 |
| R4 | 4 | 5/30 | 5095 | 1019.0 |
| R4 | 8 | 8/30 | 10150 | 1268.8 |

![Fixed-policy sampling and token cost](fixed-policy-sampling.png)

- R1 G=2, informative groups by sampling seed: {'42': 1, '123': 1, '2027': 1}.
- R1 G=4, informative groups by sampling seed: {'42': 2, '123': 2, '2027': 1}.
- R1 G=8, informative groups by sampling seed: {'42': 3, '123': 3, '2027': 2}.

All 248 trajectories passed event/reward/token-mask replay. Full model parameter hashes before and after sampling match. The repeated first prompt/seed block was token-identical. This one local repeat check does not establish general GPU determinism or explain the prior R3/R4 variability.

## What this comparison can and cannot show

- Nested prefixes share samples; 30 blocks are not 30 independent tasks.
- Monotonic contrast with G is built into nested prefixes; magnitude is descriptive.
- No gradients or optimizer steps measured; contrast is not proof of an update.
- One repeat check cannot explain cross-run R3/R4 variability.
- Training tasks seen by SFT; not a held-out capability benchmark.

The primary G=2/4/8 comparisons take the first 2/4/8 responses of the same blocks.
Once contrast appears, larger nested prefixes retain it by construction. The
useful observation is how often extra samples expose a contrast and their measured
token cost in this fixed setting. This is not a significance test proving G=8 is
better, an independent comparison of 90 groups, or a measurement of optimizer updates.
Tokens per informative group is a diagnostic ratio, not a recommended compute
allocation or a dollar cost. It ignores token-gradient quality and training effects.

## Reproduce

CPU replay of published evidence:

```sh
uv run python scripts/check_diagnostic_case.py
```

Fresh GPU generation requires the documented local model and SFT adapter. Use a
new output directory; the commands refuse overwrites:

```sh
python -m tooluse.sampling_probe run --run experiments/NEW_PROBE
python -m tooluse.sampling_probe analyze --run experiments/NEW_PROBE
```

To create a separate timestamped freeze, use `python -m tooluse.sampling_probe freeze
--config configs/NEW_PROBE.json`. This does not rewrite the historical experiment.

[Frozen protocol](../../configs/sampling-probe-v1.json) ·
[Raw trajectories](../../experiments/sampling-probe-v1/rollouts.jsonl) ·
[All group statistics](../../experiments/sampling-probe-v1/analysis.json) ·
[Runtime and model hashes](../../experiments/sampling-probe-v1/runtime.json) ·
[Case study](../../research/diagnostic-case-study.md)
