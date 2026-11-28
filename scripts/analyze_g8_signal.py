"""Secondary, post-design diagnostic of whether cost terms changed sampled advantages.

These are counterfactual scores on each condition's own fixed training traces,
not causal comparisons of separately sampled policies. No training is changed.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from tooluse.learning_signal import normalized_advantages, summarize_run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    results = []
    for condition in ("R1", "R2", "R3", "R4"):
        folder = args.runs / ("train-" + condition)
        evidence = summarize_run(folder)
        grouped = defaultdict(list)
        for line in (folder / "rollouts.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)["summary"]
            grouped[row["group_id"]].append(row)
        groups = []
        for group_id, rows in grouped.items():
            advantages = {
                c: normalized_advantages([r["rewards"][c] for r in rows])
                for c in ("R1", "R2", "R3", "R4")
            }
            reference = "R3" if condition == "R4" else "R1"
            delta = max(
                abs(a - b)
                for a, b in zip(advantages[condition], advantages[reference], strict=True)
            )

            def ordering(left, right, reward):
                difference = left["rewards"][reward] - right["rewards"][reward]
                return (difference > 0) - (difference < 0)

            preference_changes = sum(
                ordering(left, right, condition) != ordering(left, right, reference)
                for i, left in enumerate(rows)
                for right in rows[i + 1 :]
            )
            groups.append(
                dict(
                    group_id=group_id,
                    task_id=rows[0]["task_id"],
                    correct_varies=len({r["correct"] for r in rows}) > 1,
                    charged_calls_vary=len({r["charged_calls"] for r in rows}) > 1,
                    successful_calls_vary=len({r["successful_calls"] for r in rows}) > 1,
                    duplicates_vary=len({r["duplicate_calls"] for r in rows}) > 1,
                    counterfactual_reference=reference,
                    max_abs_advantage_difference=delta,
                    cost_term_changes_advantages=delta > 1e-5,
                    pairwise_reward_order_changes=preference_changes,
                )
            )
        results.append(
            dict(
                condition=condition,
                informative_groups=evidence["informative_groups"],
                total_groups=evidence["total_groups"],
                groups_with_cost_advantage_change=sum(
                    g["cost_term_changes_advantages"] for g in groups
                ),
                groups_with_preference_change=sum(
                    g["pairwise_reward_order_changes"] > 0 for g in groups
                ),
                groups=groups,
            )
        )
    result = dict(
        scope="Secondary post-design diagnostic; fixed own-run trajectories, not causal inference",
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        numerical_tolerance=1e-5,
        interpretation="Small advantage-magnitude changes can come from normalization epsilon; "
        "pairwise reward-order changes identify changed sampled preferences including broken ties.",
        conditions=results,
    )
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps([{k: v for k, v in r.items() if k != "groups"} for r in results], indent=2))


if __name__ == "__main__":
    main()
