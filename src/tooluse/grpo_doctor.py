"""Inspect explicit GRPO group telemetry without Torch, GPUs or network access.

External telemetry is self-reported. Only --run performs this repository's replay
audit. Missing measurements stay unknown; scalar loss is never an update proxy.
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from tooluse.learning_signal import normalized_advantages, summarize_run


def number(value, label, *, nonnegative=False):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    if nonnegative and value < 0:
        raise ValueError(f"{label} cannot be negative")
    return value


def inspect_groups(rows):
    if not rows:
        raise ValueError("at least one group is required")
    groups, seen = [], set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each group must be a JSON object")
        if type(row.get("schema_version")) is not int or row["schema_version"] != 1:
            raise ValueError("schema_version must be 1")
        for field in ("run_id", "group_id"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"{field} must be a nonempty string")
        key = (row["run_id"], row["group_id"])
        if key in seen:
            raise ValueError("duplicate run/group identity")
        seen.add(key)
        rewards = row.get("rewards")
        if not isinstance(rewards, list) or len(rewards) < 2:
            raise ValueError("rewards must contain at least two samples of one prompt")
        for r in rewards:
            number(r, "reward")
        expected = normalized_advantages(rewards)
        contrast = max(rewards) != min(rewards)
        gradient, delta = row.get("gradient_norm"), row.get("max_parameter_delta")
        for field, v in (("gradient_norm", gradient), ("max_parameter_delta", delta)):
            if v is not None:
                number(v, field, nonnegative=True)
        if row.get("loss") is not None:
            number(row["loss"], "loss")
        tokens = row.get("generated_tokens")
        if tokens is not None and (
            not isinstance(tokens, list)
            or len(tokens) != len(rewards)
            or any(type(n) is not int or n < 0 for n in tokens)
        ):
            raise ValueError("generated_tokens must be one nonnegative integer per reward")
        advantages = row.get("advantages")
        match = None
        if advantages is not None:
            if row.get("advantage_normalization") != "sample_std_eps_1e-4":
                raise ValueError("declare supported advantage_normalization before comparison")
            if not isinstance(advantages, list) or len(advantages) != len(rewards):
                raise ValueError("advantages must align with rewards")
            for a in advantages:
                number(a, "advantage")
            # Microbatch shuffling can change order. This checks a multiset, not alignment.
            match = all(
                math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-5)
                for a, b in zip(sorted(advantages), sorted(expected), strict=True)
            )
        findings = []
        if not contrast:
            findings.append("NO_REWARD_CONTRAST")
        if match is False:
            findings.append("ADVANTAGE_MISMATCH")
        if gradient is None:
            findings.append("GRADIENT_NOT_MEASURED")
        elif gradient == 0 and contrast:
            findings.append("CONTRAST_WITH_ZERO_GRADIENT")
        elif gradient > 0 and not contrast:
            findings.append("GRADIENT_WITHOUT_REWARD_CONTRAST")
        if delta is None:
            findings.append("UPDATE_NOT_MEASURED")
        elif delta == 0:
            findings.append("NO_PARAMETER_CHANGE")
            if gradient is not None and gradient > 0:
                findings.append("GRADIENT_WITHOUT_UPDATE")
        elif gradient == 0:
            findings.append("UPDATE_WITH_ZERO_RECORDED_GRADIENT")
        groups.append(
            dict(
                run_id=key[0],
                group_id=key[1],
                size=len(rewards),
                reward_contrast=contrast,
                expected_advantages=expected,
                actual_advantages_match=match,
                gradient_norm=gradient,
                max_parameter_delta=delta,
                generated_tokens=sum(tokens) if tokens is not None else None,
                findings=findings,
            )
        )
    counts = dict(Counter(f for g in groups for f in g["findings"]))
    return dict(
        schema_version=1,
        groups=groups,
        group_count=len(groups),
        findings=counts,
        informative_groups=sum(g["reward_contrast"] for g in groups),
        interpretation={code: EXPLANATIONS[code] for code in counts},
        limitations=[
            "Self-reported telemetry does not verify model execution or provenance.",
            "Reward contrast is necessary for this normalized reward term, "
            "not sufficient for an update.",
            "KL, auxiliary terms, optimizer state and weight decay can also affect updates.",
            "No update or capability conclusion is inferred from scalar loss.",
            "Expected advantages assume per-group sample std plus 1e-4; "
            "other GRPO variants differ.",
            "Advantage comparison checks the complete group multiset, not sample alignment.",
        ],
    )


EXPLANATIONS = {
    "NO_REWARD_CONTRAST": (
        "All sampled returns match. This group's normalized reward advantages are zero. "
        "Inspect correctness/reward diversity before increasing training length."
    ),
    "ADVANTAGE_MISMATCH": (
        "Recorded advantages disagree with declared normalization. Check grouping, "
        "reward aggregation, normalization and collection timing."
    ),
    "GRADIENT_NOT_MEASURED": (
        "Gradient signal is unknown. Record a finite norm after backward "
        "and before the optimizer step."
    ),
    "CONTRAST_WITH_ZERO_GRADIENT": (
        "Reward contrast exists but the recorded gradient is zero. Inspect loss masks, "
        "trainable parameters, graph connectivity and measurement timing."
    ),
    "GRADIENT_WITHOUT_REWARD_CONTRAST": (
        "A gradient exists despite equal rewards. KL or other terms may contribute; "
        "do not label this reward-driven learning."
    ),
    "UPDATE_NOT_MEASURED": (
        "Parameter change is unknown. Compare the same trainable tensors "
        "immediately before and after an optimizer step."
    ),
    "NO_PARAMETER_CHANGE": (
        "The reported maximum parameter delta is zero; "
        "no measured change at that observation scope."
    ),
    "GRADIENT_WITHOUT_UPDATE": (
        "A gradient was recorded but parameters did not change. Check optimizer membership, "
        "step execution, learning rate, skipped steps and precision."
    ),
    "UPDATE_WITH_ZERO_RECORDED_GRADIENT": (
        "Parameters changed with a zero recorded gradient. Check measurement timing, "
        "optimizer state and weight decay before interpreting the cause."
    ),
}


def from_run(path):
    audited = summarize_run(path)
    if len(audited["gradient_norms"]) != len(audited["groups"]):
        raise ValueError("one gradient observation per archived group is required")
    manifest = json.loads((path / "run_manifest.json").read_text(encoding="utf-8"))
    rows = []
    for i, group in enumerate(audited["groups"]):
        row = dict(
            schema_version=1,
            run_id=path.name,
            group_id=str(i),
            rewards=group["rewards"],
            gradient_norm=audited["gradient_norms"][i],
            max_parameter_delta=None,
        )
        if "actual_advantages" in group:
            row.update(
                advantages=group["actual_advantages"], advantage_normalization="sample_std_eps_1e-4"
            )
        rows.append(row)
    report = inspect_groups(rows)
    report["evidence_source"] = "repository event/reward/group/token-mask replay"
    report["run_evidence"] = dict(
        condition=manifest["condition"],
        changed_adapter_tensors=audited["changed_adapter_tensors"],
        max_adapter_abs_change=audited["max_adapter_abs_change"],
        nonzero_gradient_steps=audited["nonzero_gradient_steps"],
        adapter_reload_exact=audited["adapter_reload_exact"],
        frozen_weights_unchanged=audited["frozen_weights_unchanged"],
        actual_advantages_verified=audited["actual_advantages_verified"],
        parameter_measurement_scope="start versus end of run, not individual steps",
    )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="portable schema-v1 JSONL group telemetry")
    source.add_argument("--run", type=Path, help="audit an existing repository training run")
    p.add_argument("--output", type=Path, help="new JSON output path; default stdout")
    p.add_argument("--summary", action="store_true", help="omit per-group detail")
    args = p.parse_args()
    if args.run:
        result = from_run(args.run)
    else:
        result = inspect_groups(
            [
                json.loads(s)
                for s in args.input.read_text(encoding="utf-8").splitlines()
                if s.strip()
            ]
        )
        result["evidence_source"] = "external self-reported telemetry; not independently replayed"
    if args.summary:
        result = {k: v for k, v in result.items() if k != "groups"}
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text)
        print(json.dumps({k: v for k, v in result.items() if k != "groups"}, indent=2))
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
