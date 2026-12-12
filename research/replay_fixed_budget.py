"""Replay the archived sampling probe and regroup the same 240 nonrepeat draws on CPU."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCHIVE = Path("experiments/sampling-probe-v1")
SHA256 = {
    "protocol.json": "e454a11228bfa4c51c35eadcd0e52cca7fb40b1a7ccb7a46c0d2bad07e46b9cb",
    "rollouts.jsonl": "0ad157cad8fbe43ca919c85a3383d12415d236464fa2d94e498a2c7087f0f885",
    "runtime.json": "a1a8ecac09976169d3798bd874212eeaae97690d1a5b92da80d21869bb4d6633",
}


def mixed(group):
    return len({s["correct"] for s in group}) > 1


def regroup(blocks, g, tokens):
    # Every g-subset is equally likely to occur in a random equal-sized partition.
    weight = Fraction(8 // g, comb(8, g))
    count = covered = 0
    for block in blocks:
        for group in combinations(block, g):
            if mixed(group):
                count += 1
                covered += sum(s["model_generated_tokens"] for s in group)
    return {
        "groups": len(blocks) * (8 // g),
        "expected_mixed": round(float(weight * count), 6),
        "expected_mixed_per_1k_generated": round(float(weight * count * 1000 / tokens), 6),
        "expected_share_generated_in_mixed": round(float(weight * covered / tokens), 6),
    }


def replay(repo):
    for name, sha in SHA256.items():
        if hashlib.sha256((repo / ARCHIVE / name).read_bytes()).hexdigest() != sha:
            raise ValueError(f"Archived input changed: {name}")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(repo / "src"))
    from tooluse import environment
    from tooluse.audit import canonical_json as canon

    if Path(environment.__file__).resolve() != (repo / "src/tooluse/environment.py").resolve():
        raise ValueError("Expected the selected checkout's environment")
    protocol = json.loads((repo / ARCHIVE / "protocol.json").read_bytes())
    tasks = {t["task_id"]: t for t in protocol["tasks"]}
    runtime = json.loads((repo / ARCHIVE / "runtime.json").read_bytes())
    if (
        runtime["status"] != "completed"
        or runtime["parameter_hash_before"] != runtime["parameter_hash_after"]
    ):
        raise ValueError("Original probe incomplete or parameters changed")
    schedule = runtime["blocks"]
    records = [
        json.loads(line) for line in (repo / ARCHIVE / "rollouts.jsonl").read_bytes().splitlines()
    ]
    for i, row in enumerate(records):
        s = row["summary"]
        t = tasks[schedule[i // 8]["task_id"]]
        episode = environment.Episode(
            t, 8, run_id=s["run_id"], episode_id=str(i), group_id=str(i // 8)
        )
        for event in row["events"]:
            if event["status"] == "parse_error":
                episode.parse_error(event["arguments"]["raw"])
            else:
                episode.call(
                    event["tool"],
                    event["arguments"],
                    final_only=event["denial_reason"] == "final_only",
                )
            if canon(episode.events[-1]) != canon(event):
                raise ValueError(f"Event mismatch in trajectory {i}")
        episode.finish(s["final_answer"], s["termination_reason"])
        if canon(episode.summary()) != canon({k: s[k] for k in episode.summary()}):
            raise ValueError(f"Reward mismatch in trajectory {i}")
        mask = row["policy_loss_mask"]
        if (
            len(mask) != len(row["completion_ids"])
            or sum(mask) != s["model_generated_tokens"]
            or mask.count(0) != s["environment_tokens"]
            or sum(turn["generated_tokens"] for turn in row["turns"]) != sum(mask)
        ):
            raise ValueError(f"Token mismatch in trajectory {i}")
    for first, repeat in zip(records[:8], records[-8:], strict=True):
        if any(first[key] != repeat[key] for key in ("completion_ids", "policy_loss_mask")):
            raise ValueError("Repeat check failed")
    rows = [r["summary"] for r in records]
    blocks = []
    by_prompt = Counter()
    for item in schedule:
        if item["repeat"]:
            continue
        block = [s for s in rows if s["group_id"] == item["group_id"]]
        if len(block) != 8 or any(s["correct"] != s["rewards"]["R1"] for s in block):
            raise ValueError("Expected eight binary R1 draws per block")
        blocks.append(block)
        by_prompt[item["task_id"]] += int(mixed(block))
    draws = [s for b in blocks for s in b]
    tokens = sum(s["model_generated_tokens"] for s in draws)
    return {
        "replayed": len(records),
        "repeat_identical": len(rows) - len(draws),
        "unique_prompts": len(tasks),
        "prefix_mixed": {str(g): sum(mixed(b[:g]) for b in blocks) for g in (2, 4, 8)},
        "fixed_budget": {
            "blocks": len(blocks),
            "draws": len(draws),
            "correct": sum(s["correct"] for s in draws),
            "termination": dict(Counter(s["termination_reason"] for s in draws)),
            "generated_tokens": tokens,
            "regrouping": {str(g): regroup(blocks, g, tokens) for g in (2, 4, 8)},
        },
        "mixed_blocks_by_prompt": dict(by_prompt),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parent)
    result = replay(parser.parse_args().repo.resolve())
    if result != json.loads((HERE / "fixed-budget.json").read_bytes()):
        raise SystemExit("Recomputed statistics differ from fixed-budget.json")
    print(json.dumps(result, indent=2))
