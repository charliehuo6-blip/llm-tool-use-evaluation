"""Replay actual training-smoke traces independently of the GPU process."""

import argparse
import json
from pathlib import Path

from tooluse.audit import canonical_json
from tooluse.environment import Episode


def audit(path):
    manifest = json.loads((path / "run_manifest.json").read_text(encoding="utf-8"))
    tasks = {t["task_id"]: t for t in json.loads((path / "train_tasks.json").read_text())}
    rows = [json.loads(line) for line in (path / "rollouts.jsonl").read_text().splitlines()]
    if len(rows) != manifest["rollouts"] or len(rows) != manifest["reward_calls"]:
        raise ValueError("rollout/reward counts do not match saved traces")
    seen_ids = set()
    for row in rows:
        summary = row["summary"]
        if summary["episode_id"] in seen_ids:
            raise ValueError("duplicate episode ID")
        seen_ids.add(summary["episode_id"])
        task = tasks[summary["task_id"]]
        if task["split"] != "train":
            raise ValueError("smoke trained on a non-train task")
        env = Episode(
            task,
            summary["budget"],
            run_id=summary["run_id"],
            episode_id=summary["episode_id"],
            group_id=summary["group_id"],
        )
        for event in row["events"]:
            if event["status"] == "parse_error":
                env.parse_error(event["arguments"]["raw"])
            else:
                env.call(
                    event["tool"],
                    event["arguments"],
                    final_only=event["denial_reason"] == "final_only",
                )
            if canonical_json(env.events[-1]) != canonical_json(event):
                raise ValueError("environment event replay mismatch")
        env.finish(summary["final_answer"], summary["termination_reason"])
        expected = env.summary()
        if canonical_json({k: summary[k] for k in expected}) != canonical_json(expected):
            raise ValueError("terminal scoring replay mismatch")
        mask = row["policy_loss_mask"]
        if len(mask) != len(row["completion_ids"]) or any(
            type(v) is not int or v not in (0, 1) for v in mask
        ):
            raise ValueError("invalid token mask")
        if (
            sum(mask) != summary["model_generated_tokens"]
            or mask.count(0) != summary["environment_tokens"]
        ):
            raise ValueError("token counts do not match policy/environment masks")
        if sum(turn["generated_tokens"] for turn in row["turns"]) != sum(mask):
            raise ValueError("turn tokens do not sum to model tokens")
    for i, group in enumerate(manifest["groups"]):
        actual = [r["summary"]["task_id"] for r in rows if r["summary"]["group_id"] == str(i)]
        if actual != group["task_ids"] or len(set(actual)) != 1:
            raise ValueError("GRPO task-group evidence mismatch")
    return {
        "kind": "independent_cpu_replay_of_actual_gpu_training",
        "status": "passed",
        "episodes_replayed": len(rows),
        "groups_checked": len(manifest["groups"]),
        "environment_tokens": sum(r["policy_loss_mask"].count(0) for r in rows),
        "model_generated_tokens": sum(sum(r["policy_loss_mask"]) for r in rows),
        "original_training_gate_status": manifest["status"],
        "scope": "event/scoring/group/mask accounting, not statistical model evaluation",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.run)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
