"""Freeze local-pilot cohorts and source/checkpoint fingerprints before test inference."""

import argparse
import hashlib
from datetime import datetime, timezone
from pathlib import Path

from tooluse.audit import canonical_json, task_digest
from tooluse.evaluate import write_json
from tooluse.prepare import read_bank, stratified_ids
from tooluse.study_evaluate import digest_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "adapter", "data", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("freeze is immutable; choose a new output")
    bank, _ = read_bank(args.data)
    jobs = []
    for split, count in [("test_id", 20), ("test_ood", 20), ("adversarial", 10)]:
        ids = stratified_ids(bank[split], count, 314159)
        selected = {t["task_id"]: t for t in bank[split]}
        cohort = [selected[i] for i in ids]
        budgets = [0, 1, 2, 4, 8] if split == "test_id" else [2, 8]
        for budget in budgets:
            jobs.append(
                dict(split=split, budget=budget, task_ids=ids, dataset_sha256=task_digest(cohort))
            )
    base = digest_file(args.checkpoint / "model.safetensors")
    adapter = digest_file(args.adapter / "adapter_model.safetensors")
    shared = ["environment", "tools", "qwen_protocol", "rewards", "scoring", "audit"]

    def fingerprints(modules):
        return {f"src/tooluse/{m}.py": digest_file(f"src/tooluse/{m}.py") for m in modules}

    config = dict(
        status="frozen_local_single_seed_pilot",
        created_utc=datetime.now(timezone.utc).isoformat(),
        scope="20 ID, 20 OOD, 10 adversarial tasks; 160 episodes/model; one training seed",
        seed=42,
        model_path=args.checkpoint.as_posix(),
        initial_adapter=args.adapter.as_posix(),
        data_path=args.data.as_posix(),
        base_sha256=base,
        adapter_sha256=adapter,
        initial_checkpoint_sha256=hashlib.sha256(
            canonical_json([base, adapter]).encode()
        ).hexdigest(),
        train_digest=task_digest(bank["train"]),
        training=dict(
            steps=20,
            group_size=2,
            lora_r=8,
            model_tokens=512,
            learning_rate=1e-5,
            beta=0.04,
            temperature=1.0,
        ),
        training_sources=fingerprints(["train", "prepare"] + shared),
        evaluation_sources=fingerprints(["study_evaluate", "study_rollout", "prepare"] + shared),
        analysis_sources=fingerprints(["statistics", "metrics"]),
        evaluation_jobs=jobs,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, config)
    print("Frozen before reward-condition training and test inference:", args.output)


if __name__ == "__main__":
    main()
