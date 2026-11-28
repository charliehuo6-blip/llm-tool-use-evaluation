"""Audit evaluation artifacts against the actual frozen tasks and tool traces."""

import hashlib
import json
import math
import re

from tooluse.environment import Episode

HEX_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
KINDS = {"model_evaluation", "scripted_test_fixture"}


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def task_digest(tasks):
    """Semantic digest: sorted full selected task records, including private truth."""
    return hashlib.sha256(
        canonical_json(sorted(tasks, key=lambda t: t["task_id"])).encode()
    ).hexdigest()


def _integer(value, label):
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")


def audit_bundle(bundle, tasks):
    """Fail on corruption; explicitly return missing coverage without scoring it.

    Replays environment events, not a tokenizer/model transcript. A valid audit does
    not establish genuine model provenance or correctness of policy loss masks.
    """
    if bundle.get("kind") not in KINDS:
        raise ValueError("unknown artifact kind")
    if bundle.get("condition") not in {"R1", "R2", "R3", "R4", "M0", "M0-SFT"}:
        raise ValueError("unknown condition")
    for key in ("training_seed", "evaluation_seed", "budget"):
        _integer(bundle.get(key), key)
    for key in ("protocol_sha256", "initial_checkpoint_sha256", "checkpoint_sha256"):
        if not isinstance(bundle.get(key), str) or not HEX_SHA256.fullmatch(bundle[key]):
            raise ValueError(f"{key} must be an explicit SHA-256")
    if not isinstance(bundle.get("run_id"), str) or not bundle["run_id"]:
        raise ValueError("run_id is required")
    if not tasks or any(t["split"] != bundle.get("split") for t in tasks):
        raise ValueError("expected tasks must belong to exactly this split")
    by_id = {t["task_id"]: t for t in tasks}
    if len(by_id) != len(tasks):
        raise ValueError("duplicate expected task ID")
    if bundle.get("dataset_sha256") != task_digest(tasks):
        raise ValueError("selected dataset digest mismatch")
    if not isinstance(bundle.get("episodes"), list) or not isinstance(bundle.get("missing"), list):
        raise ValueError("episodes and missing must be explicit lists")
    seen, episode_ids = set(), set()
    for record in bundle["episodes"]:
        summary, events = record["summary"], record["events"]
        task_id = summary["task_id"]
        if task_id not in by_id or task_id in seen:
            raise ValueError("unknown or duplicate observed task")
        if summary["run_id"] != bundle["run_id"] or summary["budget"] != bundle["budget"]:
            raise ValueError("episode run/budget mismatch")
        episode_id = summary["episode_id"]
        if not isinstance(episode_id, str) or not episode_id or episode_id in episode_ids:
            raise ValueError("invalid or duplicate episode ID")
        episode_ids.add(episode_id)
        seen.add(task_id)
        replay = Episode(
            by_id[task_id],
            bundle["budget"],
            run_id=bundle["run_id"],
            episode_id=episode_id,
            group_id=summary.get("group_id"),
        )
        for event in events:
            if event["status"] == "parse_error":
                replay.parse_error(event["arguments"]["raw"])
            else:
                replay.call(
                    event["tool"],
                    event["arguments"],
                    final_only=event.get("denial_reason") == "final_only",
                )
            if canonical_json(replay.events[-1]) != canonical_json(event):
                raise ValueError(f"event replay mismatch: {task_id}")
        reason = summary["termination_reason"]
        if not isinstance(reason, str) or not reason:
            raise ValueError("termination reason required")
        if reason != "final_answer" and summary["final_answer"] is not None:
            raise ValueError("failed termination cannot supply a scored final answer")
        replay.finish(summary["final_answer"], reason)
        expected = replay.summary()
        if canonical_json({k: summary.get(k) for k in expected}) != canonical_json(expected):
            raise ValueError(f"summary replay mismatch: {task_id}")
        if bundle["kind"] == "model_evaluation":
            for key in ("model_generated_tokens", "prompt_and_tool_tokens", "peak_context_tokens"):
                _integer(summary.get(key), key)
            elapsed = summary.get("elapsed_ms")
            if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError("elapsed_ms requires a real finite measurement")
    missing_ids = set()
    for missing in bundle["missing"]:
        task_id = missing["task_id"]
        if task_id not in by_id or task_id in seen or task_id in missing_ids:
            raise ValueError("unknown, duplicate or observed missing task")
        if not isinstance(missing.get("reason"), str) or not missing["reason"].strip():
            raise ValueError("missing task must have an explicit reason")
        missing_ids.add(task_id)
    unaccounted = set(by_id) - seen - missing_ids
    if unaccounted:
        raise ValueError(f"unaccounted tasks: {sorted(unaccounted)}")
    return {
        "expected": len(tasks),
        "observed": len(seen),
        "missing": len(missing_ids),
        "complete": not missing_ids,
        "kind": bundle["kind"],
        "event_replay_passed": True,
    }
