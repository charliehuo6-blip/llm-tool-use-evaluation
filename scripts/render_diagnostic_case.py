"""Render descriptive evidence from a completed, audited fixed-policy probe."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".mpl-cache").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tooluse.audit import canonical_json
from tooluse.sampling_probe import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/diagnostic-case-study"))
    args = parser.parse_args()
    folder = Path("experiments/sampling-probe-v1")
    result = analyze(folder)
    saved = json.loads((folder / "analysis.json").read_text())
    if canonical_json(result) != canonical_json(saved):
        raise ValueError("saved sampling analysis disagrees with replay")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out / "sampling-results.md").exists():
        raise ValueError("refusing to overwrite a rendered report")
    rows = [r for r in result["summaries"] if r["condition"] == "R1"]
    sizes = [r["group_size"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.5), layout="constrained")
    colors = ["#4b708b", "#c26b34", "#21867a"]
    curves = {}
    for seed in [42, 123, 2027]:
        curve = tuple(r["by_seed"][str(seed)] for r in rows)
        curves.setdefault(curve, []).append(str(seed))
    for i, (curve, seeds) in enumerate(curves.items()):
        axes[0].plot(
            sizes,
            curve,
            marker="o",
            color=colors[i],
            label="sampling seed(s) " + "/".join(seeds),
        )
    axes[0].set(
        title="Reward-informative groups (R1)",
        xlabel="Nested prefix size G",
        ylabel="Groups with reward contrast / 10 prompts",
        xticks=sizes,
        ylim=(-0.3, 10.3),
        yticks=range(0, 11, 2),
    )
    axes[0].legend(fontsize=8)
    values = [r["tokens_per_informative_block"] for r in rows]
    axes[1].bar(
        [str(g) for g in sizes],
        [v if v is not None else 0 for v in values],
        color="#21867a",
        width=0.55,
    )
    for i, v in enumerate(values):
        axes[1].annotate(
            "undefined" if v is None else f"{v:,.0f}",
            (i, v or 0),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
        )
    axes[1].set(
        title="Generated-token cost per informative group",
        xlabel="Nested prefix size G",
        ylabel="Tokens / group with reward contrast",
    )
    axes[1].margins(y=0.18)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
    fig.suptitle(
        "Fixed SFT policy | 10 train prompts | 3 sampling seeds | temperature 1.0", fontsize=12
    )
    fig.savefig(out / "fixed-policy-sampling.png", dpi=180)
    fig.savefig(out / "fixed-policy-sampling.svg")
    plt.close(fig)
    text = """# Fixed-policy sampling follow-up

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
"""
    for r in result["summaries"]:
        ratio = r["tokens_per_informative_block"]
        text += (
            f"| {r['condition']} | {r['group_size']} | {r['informative_blocks']}/30 | "
            f"{r['generated_tokens']} | {f'{ratio:.1f}' if ratio is not None else 'undefined'} |\n"
        )
    text += "\n![Fixed-policy sampling and token cost](fixed-policy-sampling.png)\n\n"
    for r in rows:
        text += f"- R1 G={r['group_size']}, informative groups by sampling seed: {r['by_seed']}.\n"
    text += (
        f"\nAll {result['episodes_replayed']} trajectories passed event/reward/token-mask replay. "
        "Full model parameter hashes before and after sampling match. The repeated first "
        "prompt/seed block was "
        + (
            "token-identical"
            if result["same_seed_repeat_token_identical"]
            else "not token-identical"
        )
        + ". This one local repeat check does not establish general GPU determinism or "
        "explain the prior R3/R4 variability.\n\n"
    )
    text += "## What this comparison can and cannot show\n\n"
    for warning in result["limitations"]:
        text += "- " + warning + "\n"
    text += """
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
"""
    (out / "sampling-results.md").write_text(text, encoding="utf-8")
    print("Rendered audited sampling evidence in", out)


if __name__ == "__main__":
    main()
