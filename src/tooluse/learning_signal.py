"""CPU audit of real terminal reward contrasts and recorded TRL advantages."""

import argparse
import json
import math
import statistics
from pathlib import Path

from tooluse.training_audit import audit


def normalized_advantages(rewards):
    if len(rewards) < 2 or not all(math.isfinite(r) for r in rewards):
        raise ValueError("need at least two finite rewards")
    mean = statistics.mean(rewards)
    std = statistics.stdev(rewards)
    return [(r - mean) / (std + 1e-4) for r in rewards]


def summarize_run(path):
    replay = audit(path)
    manifest = json.loads((path / "run_manifest.json").read_text())
    rows = [json.loads(line) for line in (path / "rollouts.jsonl").read_text().splitlines()]
    actual_path = path / "actual_advantages.jsonl"
    actual = (
        [json.loads(line) for line in actual_path.read_text().splitlines()]
        if actual_path.exists()
        else None
    )
    if actual is not None:
        steps = {g["step"] for g in manifest["groups"]}
        if (
            sum(len(r["advantages"]) for r in actual) != len(rows)
            or any(r["step"] not in steps for r in actual)
            or any(not math.isfinite(v) for r in actual for v in r["advantages"])
        ):
            raise ValueError("invalid actual advantage count, step or value")
    groups = []
    for index, group in enumerate(manifest["groups"]):
        members = [r for r in rows if r["summary"]["group_id"] == str(index)]
        rewards = [r["summary"]["rewards"][manifest["condition"]] for r in members]
        advantages = normalized_advantages(rewards)
        item = dict(
            step=group["step"],
            task_id=group["task_ids"][0],
            rewards=rewards,
            expected_advantages=advantages,
            reward_std=statistics.stdev(rewards),
            unique_texts=len({tuple(t["model_text"] for t in r["turns"]) for r in members}),
        )
        if actual is not None:
            observed = [
                v for row in actual if row["step"] == group["step"] for v in row["advantages"]
            ]
            # TRL shuffles microbatches; compare the complete per-step multiset.
            if len(observed) != len(advantages) or not all(
                math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-6)
                for a, b in zip(sorted(observed), sorted(advantages), strict=True)
            ):
                raise ValueError("actual TRL advantages disagree with replayed terminal rewards")
            item["actual_advantages"] = observed
        groups.append(item)
    return dict(
        run=str(path),
        replay=replay,
        groups=groups,
        informative_groups=sum(g["reward_std"] > 0 for g in groups),
        total_groups=len(groups),
        actual_advantages_verified=actual is not None,
        gradient_norms=manifest["gradient_norms"],
        nonzero_gradient_steps=manifest["nonzero_gradient_steps"],
        changed_adapter_tensors=manifest["adapter_tensors_changed"],
        max_adapter_abs_change=manifest["max_adapter_abs_change"],
        frozen_weights_unchanged=manifest["frozen_base_before"] == manifest["frozen_base_after"],
        adapter_reload_exact=manifest["adapter_reload_exact"],
        peak_allocated_mib=manifest["peak_allocated_mib"],
        elapsed_seconds=manifest["elapsed_seconds"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize_run(args.run)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "groups"}, indent=2))


if __name__ == "__main__":
    main()
