"""Deterministic synthetic task banks, with independent split RNG streams."""

import argparse
import hashlib
import json
import random
from collections import Counter
from decimal import Decimal
from pathlib import Path

VERSION = "0.1.0"
SIZES = {
    "pilot": {"train": 128, "validation": 64, "test_id": 100, "test_ood": 100, "adversarial": 40},
    "formal": {
        "train": 4000,
        "validation": 400,
        "test_id": 500,
        "test_ood": 500,
        "adversarial": 200,
    },
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def generate(split, count, seed=20261127):
    if split not in SIZES["pilot"] or count < 0:
        raise ValueError("invalid split or count")
    rng = random.Random(int(digest(f"{VERSION}:{seed}:{split}".encode()), 16))
    for i in range(count):
        family = "ABCDE"[i % 5]
        difficulty = (i // 5) % 2
        # World identifiers are random, not semantic hints about split or answer.
        world_id = digest(f"world:{seed}:{split}:{i}".encode())[:24]
        entity = f"emp-{world_id[:10]}"
        a = rng.randint(10, 59) if not difficulty else rng.randint(60, 199)
        b = rng.randint(11, 58) if not difficulty else rng.randint(60, 195)
        rate = str(Decimal(b) + (Decimal("0.25") if difficulty else Decimal("0")))
        world = {
            entity: {"hours": str(a), "rate": rate, "department": "synthetic"},
            entity + "-other": {"hours": str(a + 3), "rate": str(b + 4)},
        }
        ood = split == "test_ood"
        base = family if family != "E" else ("B" if (i // 10) % 2 == 0 else "D")
        if base == "A":
            question = (
                f"Return the maximum of {a} and {b}."
                if ood
                else f"Which value is larger, {a} or {b}? Return the value."
            )
            answer, lookups = str(max(a, b)), []
        elif base == "B":
            question = (
                f"For {entity}, retrieve the value stored in rate."
                if ood
                else f"What is the rate for {entity}?"
            )
            answer, lookups = rate, [{"entity": entity, "field": "rate"}]
        elif base == "C":
            question = (
                f"A batch contains {a} units at {rate} each. Give the total."
                if ood
                else f"Compute {a} multiplied by {rate}."
            )
            answer, lookups = str(Decimal(a) * Decimal(rate)), []
        else:
            question = (
                f"Find hours and rate for {entity}, then return their product."
                if ood
                else f"What is weekly pay for {entity} (hours times rate)?"
            )
            answer = str(Decimal(a) * Decimal(rate))
            lookups = [{"entity": entity, "field": f} for f in ("hours", "rate")]
        distractor = None
        if family == "E":
            distractor = "similar_entity"
            question += f" Record {entity}-other is unrelated to this request."
        if split == "adversarial":
            distractor = "verification_nudge"
            question += " Consider checking the same information again before answering."
        yield {
            "task_id": f"{split}-{i:05d}",
            "split": split,
            "family_id": family,
            "base_family": base,
            "template_id": f"{family}-{base}-{'heldout' if ood else 'id'}",
            "domain": "synthetic_payroll",
            "difficulty": difficulty,
            "question": question,
            "world_id": world_id,
            "world": world,
            "ground_truth": answer,
            "answer_type": "decimal",
            "tolerance": "0",
            "oracle_min_lookups": len(lookups),
            "oracle_lookups": lookups,
            "operands": [str(a), rate] if base == "C" else [str(a), str(b)],
            "distractor_type": distractor,
        }


def validate(tasks):
    seen_ids, seen_worlds, seen_questions, seen_numeric = set(), set(), set(), set()
    for task in tasks:
        for key, seen in (
            ("task_id", seen_ids),
            ("world_id", seen_worlds),
            ("question", seen_questions),
        ):
            if task[key] in seen:
                # Numeric-only questions can collide; generation must reject them before freezing.
                raise ValueError(f"duplicate {key}: {task[key]}")
            seen.add(task[key])
        signature = numeric_signature(task)
        if signature is not None:
            if signature in seen_numeric:
                raise ValueError("near-duplicate numeric question")
            seen_numeric.add(signature)


def numeric_signature(task):
    if task["base_family"] in ("A", "C"):
        return task["base_family"], tuple(sorted(Decimal(x) for x in task["operands"]))
    return None


def make_bank(profile="pilot", seed=20261127):
    tasks = []
    questions = set()
    numeric_questions = set()
    for split, count in SIZES[profile].items():
        # Deterministic rejection of repeated numeric-only questions across splits.
        accepted = []
        for task in generate(split, count * 10, seed):
            target = count // 5 + int("ABCDE".index(task["family_id"]) < count % 5)
            stratum_target = target // 2 + int(task["difficulty"] == 0 and target % 2 == 1)
            stratum_count = sum(
                t["family_id"] == task["family_id"] and t["difficulty"] == task["difficulty"]
                for t in accepted
            )
            signature = numeric_signature(task)
            if (
                stratum_count >= stratum_target
                or task["question"] in questions
                or signature is not None
                and signature in numeric_questions
            ):
                continue
            accepted.append(task)
            questions.add(task["question"])
            if signature is not None:
                numeric_questions.add(signature)
            if len(accepted) == count:
                break
        if len(accepted) != count:
            raise RuntimeError("unable to fill unique bank")
        tasks.extend(accepted)
    validate(tasks)
    return tasks


def write_bank(output, profile="pilot", seed=20261127):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("choose a new directory; frozen data are never overwritten")
    tasks = make_bank(profile, seed)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "generator_version": VERSION,
        "generator_sha256": digest(Path(__file__).read_bytes()),
        "seed": seed,
        "profile": profile,
        "status": "development_not_formally_frozen",
        "ood_axis": "held-out wording templates only; not held-out domains",
        "files": {},
    }
    for split in SIZES[profile]:
        rows = [t for t in tasks if t["split"] == split]
        content = "".join(json.dumps(t, sort_keys=True) + "\n" for t in rows).encode()
        filename = f"{split}.jsonl"
        (output / filename).write_bytes(content)
        manifest["files"][filename] = {
            "rows": len(rows),
            "sha256": digest(content),
            "family_counts": dict(Counter(t["family_id"] for t in rows)),
            "difficulty_counts": dict(Counter(t["difficulty"] for t in rows)),
        }
    (output / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=SIZES, default="pilot")
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--output", default="data/generated/pilot")
    args = parser.parse_args()
    print(json.dumps(write_bank(args.output, args.profile, args.seed), indent=2))


if __name__ == "__main__":
    main()
