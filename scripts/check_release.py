"""CPU-only release audit: frozen sources, all held-out bundles and training traces."""

import argparse
import hashlib
import json
from pathlib import Path

from tooluse.audit import audit_bundle, canonical_json
from tooluse.learning_signal import summarize_run
from tooluse.metrics import summarize
from tooluse.training_audit import audit as audit_training


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/local-pilot-v1.json"))
    p.add_argument("--runs", type=Path, default=Path("experiments/local-pilot-v1"))
    p.add_argument("--report", type=Path, default=Path("reports/local-pilot-v1"))
    args = p.parse_args()
    config = json.loads(args.config.read_text())
    if "previous_study" in config:
        previous = json.loads(Path(config["previous_study"]).read_text())
        for job in config["evaluation_jobs"]:
            old_ids = {
                tid
                for old in previous["evaluation_jobs"]
                if old["split"] == job["split"]
                for tid in old["task_ids"]
            }
            assert not old_ids.intersection(job["task_ids"]), "reused prior test cohort"
    for section in ["training_sources", "evaluation_sources", "analysis_sources"]:
        for name, expected in config[section].items():
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, name
    if "diagnostic_source_sha256" in config:
        assert (
            hashlib.sha256(Path("src/tooluse/diagnose_grpo.py").read_bytes()).hexdigest()
            == config["diagnostic_source_sha256"]
        )
    rows = json.loads((args.report / "metrics.json").read_text())
    report = {(r["condition"], r["split"], r["budget"]): r for r in rows}
    count = 0
    for c in ["M0", "M0-SFT", "R1", "R2", "R3", "R4"]:
        run = args.runs / ("eval-" + c)
        runtime = json.loads((run / "runtime.json").read_text())
        protocol = json.loads((run / "protocol.json").read_text())
        protocol_hash = hashlib.sha256(canonical_json(protocol).encode()).hexdigest()
        assert runtime["status"] == "completed" and runtime["condition"] == c
        assert runtime["base_sha256"] == config["base_sha256"]
        if c == "M0-SFT":
            assert runtime["adapter_sha256"] == config["adapter_sha256"]
        if c.startswith("R"):
            trained = json.loads((args.runs / ("train-" + c) / "run_manifest.json").read_text())
            assert runtime["adapter_sha256"] == trained["adapter_sha256"]
        for job in config["evaluation_jobs"]:
            folder = args.runs / ("eval-" + c) / f"{job['split']}-k{job['budget']}"
            bundle = json.loads((folder / "bundle.json").read_text())
            tasks = json.loads((folder / "selected_tasks.json").read_text())
            assert bundle["condition"] == c
            assert (bundle["split"], bundle["budget"]) == (job["split"], job["budget"])
            assert [t["task_id"] for t in tasks] == job["task_ids"]
            assert bundle["protocol_sha256"] == protocol_hash
            assert bundle["checkpoint_sha256"] == runtime["checkpoint_sha256"]
            assert bundle["dataset_sha256"] == job["dataset_sha256"]
            assert audit_bundle(bundle, tasks)["complete"]
            actual = summarize([r["summary"] for r in bundle["episodes"]])
            saved = report[c, job["split"], job["budget"]]
            assert canonical_json(actual) == canonical_json({k: saved[k] for k in actual})
            count += len(tasks)
    schedules = []
    train_count = 0
    for c in ["R1", "R2", "R3", "R4"]:
        folder = args.runs / ("train-" + c)
        train_count += audit_training(folder)["episodes_replayed"]
        m = json.loads((folder / "run_manifest.json").read_text())
        assert m["status"] == "passed"
        assert m["condition"] == c
        assert m["actual_steps"] == config["training"]["steps"]
        assert m["group_size"] == config["training"]["group_size"]
        assert m["seed"] == config["seed"]
        assert m["study_config_sha256"] == hashlib.sha256(args.config.read_bytes()).hexdigest()
        assert m["initial_checkpoint_sha256"] == config["initial_checkpoint_sha256"]
        assert m["frozen_base_before"] == m["frozen_base_after"]
        assert m["reference_matches_initial_adapter"] and m["adapter_reload_exact"]
        assert sum(row["policy_tokens"] for row in m["mask_checks"]) == m["model_generated_tokens"]
        if "diagnostic_source_sha256" in config:
            signal = summarize_run(folder)
            assert signal["actual_advantages_verified"]
            resolved = json.loads((folder / "resolved_config.json").read_text())
            assert resolved["num_generations"] == config["training"]["group_size"]
            assert resolved["temperature"] == config["training"]["temperature"]
        schedules.append(m["groups"])
    assert all(g == schedules[0] for g in schedules)
    assert count == 6 * sum(len(j["task_ids"]) for j in config["evaluation_jobs"])
    assert train_count == 4 * config["training"]["steps"] * config["training"]["group_size"]
    print(
        f"Release audit passed: {count} test episodes, "
        f"{train_count} training episodes, matched schedules."
    )


if __name__ == "__main__":
    main()
