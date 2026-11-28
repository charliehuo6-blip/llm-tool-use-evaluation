"""Offline GPU-stack checks. A passing preflight is NOT a passing GRPO smoke."""

import argparse
import json
import re
from pathlib import Path

from tooluse.probe import probe


def readiness(report):
    blockers = []
    packages = report.get("packages", {})
    for package in ("torch", "transformers", "trl", "peft"):
        if not packages.get(package):
            blockers.append(f"Missing package: {package}")
    version = packages.get("transformers")
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:\+.*)?", version or "")
    if version and (not match or tuple(map(int, match.groups())) < (5, 2, 0)):
        blockers.append("Transformers must be a verified stable version >=5.2.0 for native hooks")
    if report.get("import_probe") != "completed_not_rollout_validated":
        blockers.append("Installed training-stack imports have not passed")
    if not report.get("cuda_available"):
        blockers.append("PyTorch has not confirmed a usable CUDA device")
    if not report.get("environment_factory_parameter"):
        blockers.append("GRPOTrainer environment_factory API not verified")
    if not report.get("iteration_parameter"):
        blockers.append("GRPOConfig tool-turn limit API not verified")
    return {
        "ready_for_template_and_rollout_probes": not blockers,
        "ready_for_formal_training": False,
        "blockers": blockers,
        "remaining_gates": [
            "pinned_model_and_tokenizer_revision",
            "native_template_and_parser",
            "group_task_identity_and_state_isolation",
            "per_request_budget",
            "final_answer_opportunity",
            "single_reward_hook",
            "tool_token_policy_loss_mask",
            "real_optimizer_updates_and_reload",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = probe(import_gpu=True)
    report["readiness"] = readiness(report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    except OSError as exc:
        parser.exit(2, f"Preflight output failed: {exc}\n")
    if report["readiness"]["blockers"]:
        for blocker in report["readiness"]["blockers"]:
            print(f"BLOCKED: {blocker}")
        return 2
    print("Stack preflight passed. Template/rollout and actual GRPO smoke remain unverified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
