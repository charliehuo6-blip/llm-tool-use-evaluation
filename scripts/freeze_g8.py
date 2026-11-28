"""Reproduce the G=8 design with cohorts disjoint from the previous pilot.

Creates a new timestamped freeze; never changes an existing experiment. To use new
model/data paths, supply a separate previous-config copy with those paths first.
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from tooluse.audit import task_digest
from tooluse.prepare import read_bank, stratified_ids


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", type=Path, default=Path("configs/local-pilot-v1.json"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    old = json.loads(args.previous.read_text())
    config = json.loads(json.dumps(old))
    config.update(
        status="frozen_local_g8_reward_comparison",
        created_utc=datetime.now(timezone.utc).isoformat(),
        scope="Single seed; 20 matched steps per R1-R4; G=8; disjoint evaluation cohorts",
        training_entrypoint="tooluse.diagnose_grpo",
        cohort_seed=20261127,
        previous_study=args.previous.as_posix(),
        diagnostic_source_sha256=hashlib.sha256(
            Path("src/tooluse/diagnose_grpo.py").read_bytes()
        ).hexdigest(),
    )
    config["training"].update(steps=20, group_size=8, temperature=1.0)
    bank, _ = read_bank(config["data_path"])
    cohorts = {}
    for split, count in [("test_id", 20), ("test_ood", 20), ("adversarial", 10)]:
        excluded = {
            tid for j in old["evaluation_jobs"] if j["split"] == split for tid in j["task_ids"]
        }
        eligible = [t for t in bank[split] if t["task_id"] not in excluded]
        ids = stratified_ids(eligible, count, config["cohort_seed"])
        by_id = {t["task_id"]: t for t in eligible}
        cohorts[split] = dict(task_ids=ids, dataset_sha256=task_digest([by_id[i] for i in ids]))
    config["evaluation_jobs"] = [
        dict(split=split, budget=k, **cohorts[split])
        for split, ks in [
            ("test_id", [0, 1, 2, 4, 8]),
            ("test_ood", [2, 8]),
            ("adversarial", [2, 8]),
        ]
        for k in ks
    ]
    for section, names in [
        ("training_sources", ["src/tooluse/diagnose_grpo.py", "scripts/run_pilot.py"]),
        ("analysis_sources", ["src/tooluse/report.py", "src/tooluse/learning_signal.py"]),
    ]:
        for name in names:
            config[section][name] = hashlib.sha256(Path(name).read_bytes()).hexdigest()
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2)
        stream.write("\n")
    print("Created independent G=8 freeze:", args.output)


if __name__ == "__main__":
    main()
