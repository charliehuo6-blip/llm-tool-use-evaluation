"""Prepare hash-checked, matched schedules; no training or test evaluation occurs."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from tooluse.audit import canonical_json, task_digest
from tooluse.generate_data import SIZES, validate


def read_bank(path):
    path = Path(path)
    manifest = json.loads((path / "dataset_manifest.json").read_text(encoding="utf-8"))
    expected = {f"{split}.jsonl" for split in SIZES["pilot"]}
    if set(manifest["files"]) != expected:
        raise ValueError("manifest must contain exactly the five expected split files")
    bank = {}
    for filename in sorted(expected):
        payload = (path / filename).read_bytes()
        details = manifest["files"][filename]
        if hashlib.sha256(payload).hexdigest() != details["sha256"]:
            raise ValueError(f"dataset file checksum mismatch: {filename}")
        tasks = [json.loads(line) for line in payload.decode("utf-8").splitlines() if line]
        split = filename.removesuffix(".jsonl")
        if len(tasks) != details["rows"] or any(t["split"] != split for t in tasks):
            raise ValueError(f"dataset split/count mismatch: {filename}")
        if len({t["task_id"] for t in tasks}) != len(tasks):
            raise ValueError(f"duplicate task IDs: {filename}")
        bank[split] = tasks
    validate([task for tasks in bank.values() for task in tasks])
    return bank, manifest


def stratified_ids(tasks, count, seed, *, repeat=False):
    if type(count) is not int or count < 1 or not tasks:
        raise ValueError("positive count and nonempty task bank required")
    if len({t["task_id"] for t in tasks}) != len(tasks):
        raise ValueError("duplicate task IDs")
    if not repeat and count > len(tasks):
        raise ValueError("subset cannot exceed task bank")
    rng = random.Random(seed)
    strata = defaultdict(list)
    for task in sorted(tasks, key=lambda t: t["task_id"]):
        strata[(task["family_id"], task["difficulty"])].append(task["task_id"])
    pools = {}
    for key in sorted(strata):
        pools[key] = rng.sample(strata[key], len(strata[key]))
    selected = []
    while len(selected) < count:
        keys = sorted(k for k in strata if pools[k] or repeat)
        rng.shuffle(keys)
        for key in keys:
            if not pools[key]:
                pools[key] = rng.sample(strata[key], len(strata[key]))
            selected.append(pools[key].pop())
            if len(selected) == count:
                break
    return selected


def prepare(bank, *, seeds=(42, 123, 2027), prompt_groups=1000, group_size=4):
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("unique nonempty training seeds required")
    if type(group_size) is not int or group_size < 2:
        raise ValueError("GRPO group must have at least two rollouts")
    if any(t["split"] != "train" for t in bank["train"]):
        raise ValueError("training schedule must use train tasks only")
    schedules = {}
    for seed in seeds:
        if type(seed) is not int or seed < 0:
            raise ValueError("training seed must be a nonnegative integer")
        ids = stratified_ids(bank["train"], prompt_groups, f"prompt-schedule:{seed}", repeat=True)
        schedules[str(seed)] = {
            "shared_by_conditions": ["R1", "R2", "R3", "R4"],
            "groups": [
                {"group_index": i, "task_id": task_id, "num_generations": group_size}
                for i, task_id in enumerate(ids)
            ],
            "schedule_sha256": hashlib.sha256(canonical_json(ids).encode()).hexdigest(),
        }
    cohorts = {}
    for split, count in (("test_id", 100), ("test_ood", 100), ("adversarial", 40)):
        selected = stratified_ids(
            bank[split], min(count, len(bank[split])), f"budget-curve-cohort:20261127:{split}"
        )
        selected_set = set(selected)
        tasks = [t for t in bank[split] if t["task_id"] in selected_set]
        cohorts[split] = {
            "task_ids": selected,
            "dataset_sha256": task_digest(tasks),
            "budgets": [0, 1, 2, 4, 8],
        }
    return {
        "status": "candidate_not_formally_frozen",
        "model_training_performed": False,
        "sampling": "balanced family/difficulty round-robin; reshuffle depleted training strata",
        "train_dataset_sha256": task_digest(bank["train"]),
        "training_schedules": schedules,
        "budget_curve_cohorts": cohorts,
        "full_test_budgets": [2, 8],
        "note": "Schedules are shared across conditions, not repeated independently per reward.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt-groups", type=int, default=1000)
    parser.add_argument("--group-size", type=int, default=4)
    args = parser.parse_args()
    try:
        bank, manifest = read_bank(args.data)
        result = prepare(bank, prompt_groups=args.prompt_groups, group_size=args.group_size)
        result["source_dataset_manifest"] = manifest
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(2, f"Preparation refused: {exc}\n")
    print(f"Wrote candidate schedules/cohorts to {args.output}; nothing was trained or frozen.")


if __name__ == "__main__":
    main()
