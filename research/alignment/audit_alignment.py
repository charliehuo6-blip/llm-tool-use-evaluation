"""Read-only position audit for the archived G=2 and G=8 GRPO training records."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
COMMIT = "d1f8db48ed6e38b09093321f79f81b37390a590b"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
TOKENIZER_SHA = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
EOS = 151645
CAP = 96
COHORTS = {"local-pilot-v1": 2, "local-g8-v2": 8}
CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def read_tokenizer(path):
    if path.is_dir():
        path = path / "tokenizer.json"
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == TOKENIZER_SHA, "wrong tokenizer bytes")
    tok = Tokenizer.from_buffer(raw)
    require(tok.token_to_id("<|im_end|>") == EOS, "unexpected EOS ID")
    return tok


def checked_bytes(repo, path, pins):
    raw = (repo / path).read_bytes()
    identity = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    require(identity == pins[path], f"input has changed: {path}")
    return raw


def encode(tok, value):
    return tok.encode(value, add_special_tokens=False).ids


def match_mask(actual, inferred):
    require(len(actual) == len(inferred), "mask width")
    for i, (a, b) in enumerate(zip(actual, inferred, strict=True)):
        require(type(a) is int and a == b, f"mask position {i}: got {a}, expected {b}")


def negative_swaps(mask):
    """Swap one adjacent policy/feedback pair at a time, preserving both totals."""
    caught = 0
    for i in range(1, len(mask)):
        if mask[i] == mask[i - 1]:
            continue
        changed = mask.copy()
        changed[i - 1], changed[i] = changed[i], changed[i - 1]
        require(sum(changed) == sum(mask), "control changed the total")
        try:
            match_mask(changed, mask)
        except ValueError as exc:
            require(str(exc).startswith(f"mask position {i - 1}:"), "wrong control failure")
            caught += 1
        else:
            raise ValueError("undetected token swap")
    return caught


def reply(text, event, budget):
    """A deliberately narrow renderer for the branches actually used in these files."""
    require(event["budget_before"] == budget, "event budget")
    calls = CALL.findall(text)
    if event["status"] == "parse_error":
        require(event["tool"] is None and not event["charged"], "parse error metadata")
        if len(calls) == text.count("<tool_call>") == text.count("</tool_call>") == 1:
            request = json.loads(calls[0])
            require(not isinstance(request.get("name"), str), "unexpected malformed call")
            require(event["arguments"] == {"raw": calls[0]}, "malformed tool text")
            payload = {"error": "Malformed tool request; use the provided schema."}
        else:
            require(event["arguments"] == {"raw": text}, "parse error text")
            payload = {"error": 'Use a tool_call block or {"final_answer":"value"}.'}
    else:
        require(
            len(calls) == text.count("<tool_call>") == text.count("</tool_call>") == 1,
            "expected one call",
        )
        request = json.loads(calls[0])
        require(
            request["name"] == event["tool"] and request["arguments"] == event["arguments"],
            "tool request",
        )
        require(
            event["status"] in ("success", "failed", "invalid") and event["charged"],
            "event status",
        )
        budget -= 1
        payload = {
            "remaining_budget": budget,
            "result": event["result"],
            "status": event["status"],
        }
    require(event["budget_after"] == budget > 0, "unsupported exhausted budget")
    return payload


def reconstruct(row, tok):
    """Build expected spans before inspecting mask, turn counts or token totals."""
    s = row["summary"]
    ids = row["completion_ids"]
    turns, events = row["turns"], row["events"]
    require(len(events) == len(turns) - 1 and 1 <= len(turns) <= 8, "turn/event lineage")
    require(
        s["termination_reason"] == "final_answer" and s["budget"] == 8,
        "episode protocol",
    )
    inferred, lengths, anomalies = [], [], []
    counts = Counter(rows=1, turns=len(turns), feedback_rows=int(bool(events)), events=len(events))
    budget = 8
    for i, turn in enumerate(turns):
        require(turn["turn"] == i and turn["final_only"] is False, "unsupported turn")
        require(sum(lengths) + CAP <= 512 - 64, "unsupported shortened cap")
        start = len(inferred)
        window = ids[start : start + CAP]
        sampled_eos = EOS in window
        length = window.index(EOS) + 1 if sampled_eos else CAP
        segment = window[:length]
        require(len(segment) == length, "truncated model span")
        text = turn["model_text"]
        require(tok.decode(segment, skip_special_tokens=True) == text, "model text mismatch")
        if encode(tok, text) + ([EOS] if sampled_eos else []) != segment:
            anomalies.append(
                {
                    "episode": s["episode_id"],
                    "turn": i,
                    "offset": start,
                    "length": length,
                }
            )
        inferred.extend([1] * length)
        lengths.append(length)
        counts["sampled_eos"] += int(sampled_eos)
        counts["policy_tokens"] += length
        if i == len(events):
            require(
                json.loads(text.strip()) == {"final_answer": s["final_answer"]},
                "final answer",
            )
            break
        event = events[i]
        require(
            all(event[k] == s[k] for k in ("run_id", "episode_id", "group_id", "task_id"))
            and event["event_index"] == i,
            "event identity",
        )
        payload = reply(text, event, budget)
        budget = event["budget_after"]
        require(sum(lengths) < 512 - 64 and i < 7, "unsupported final-only suffix")
        body = json.dumps(payload, sort_keys=True)
        feedback = (
            ("" if sampled_eos else "<|im_end|>")
            + "\n<|im_start|>user\n<tool_response>\n"
            + body
            + "\n</tool_response><|im_end|>\n<|im_start|>assistant\n"
        )
        suffix = encode(tok, feedback)
        pos = len(inferred)
        require(ids[pos : pos + len(suffix)] == suffix, "feedback span mismatch")
        inferred.extend([0] * len(suffix))
        counts["feedback_tokens"] += len(suffix)
        counts["inserted_eos_at_cap"] += int(not sampled_eos)
        counts["event_" + event["status"]] += 1
    require(len(ids) == len(inferred), "unconsumed completion IDs")
    require(lengths == [t["generated_tokens"] for t in turns], "turn count mismatch")
    require(
        sum(lengths) == s["model_generated_tokens"]
        and inferred.count(0) == s["environment_tokens"],
        "summary totals",
    )
    return inferred, counts, anomalies


def audit_row(row, tok):
    inferred, counts, anomalies = reconstruct(row, tok)
    match_mask(row["policy_loss_mask"], inferred)
    counts["detected_boundary_swaps"] = negative_swaps(inferred)
    require(counts["detected_boundary_swaps"] == 2 * len(row["events"]), "swap coverage")
    return counts, anomalies


def compare_group(expected, observed):
    require(Counter(expected) == Counter(observed), "loss-check count multiset")
    return sum(a != b for a, b in zip(expected, observed, strict=True))


def audit_run(rows, manifest, tok, g, condition):
    require(
        manifest["condition"] == condition and manifest["group_size"] == g,
        "run identity",
    )
    require(
        manifest["model_token_limit"] == 512 and manifest["revision"] == REVISION,
        "generation config",
    )
    require(
        manifest["download_manifest"]["files"]["tokenizer.json"]["sha256"] == TOKENIZER_SHA,
        "manifest tokenizer mismatch",
    )
    groups = manifest["groups"]
    checks = manifest["mask_checks"]
    require(
        len(rows) == len(checks) == manifest["rollouts"] == 20 * g and len(groups) == 20,
        "incomplete run",
    )
    total = Counter(groups=20)
    anomalies = []
    for group_id, group in enumerate(groups):
        expected = []
        offset = group_id * g
        require(
            group["step"] == group_id
            and len(set(group["task_ids"])) == 1
            and len(group["task_ids"]) == g,
            "prompt group",
        )
        for j in range(offset, offset + g):
            row = rows[j]
            s = row["summary"]
            require(
                s["run_id"] == "train-" + condition
                and s["task_id"] == group["task_ids"][0]
                and s["group_id"] == str(group_id)
                and s["episode_id"] == str(j),
                "row identity",
            )
            try:
                counts, exceptions = audit_row(row, tok)
            except ValueError as exc:
                raise ValueError(f"episode {j}: {exc}") from exc
            total.update(counts)
            anomalies.extend(exceptions)
            expected.append((counts["policy_tokens"], counts["feedback_tokens"]))
        observed = [
            (r["policy_tokens"], r["environment_tokens_excluded"])
            for r in checks[offset : offset + g]
        ]
        differences = compare_group(expected, observed)
        total["groups_with_feedback"] += int(any(pair[1] for pair in expected))
        total["groups_with_order_difference"] += int(differences > 0)
        total["positions_with_order_difference"] += differences
    return dict(counts=dict(total), noncanonical_turns=anomalies)


def audit(repo, tok):
    pins = json.loads((HERE / "inputs.json").read_bytes())
    runs = {}
    combined = Counter()
    for cohort, size in COHORTS.items():
        for condition in ("R1", "R2", "R3", "R4"):
            key = cohort + "/train-" + condition
            prefix = "experiments/" + key + "/"
            manifest = json.loads(checked_bytes(repo, prefix + "run_manifest.json", pins))
            raw = checked_bytes(repo, prefix + "rollouts.jsonl", pins)
            rows = [json.loads(line) for line in raw.splitlines()]
            try:
                result = audit_run(rows, manifest, tok, size, condition)
            except ValueError as exc:
                raise ValueError(f"{key}: {exc}") from exc
            runs[key] = result
            combined.update(result["counts"])
    return dict(
        commit=COMMIT,
        tokenizer_revision=REVISION,
        tokenizer_sha256=TOKENIZER_SHA,
        runs=runs,
        combined=dict(combined),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument(
        "--check", type=Path, help="Compare against a previously computed JSON report"
    )
    args = parser.parse_args()
    result = audit(args.repo, read_tokenizer(args.tokenizer))
    if args.check:
        require(result == json.loads(args.check.read_bytes()), "results disagree")
        print("Verified", json.dumps(result["combined"], sort_keys=True))
    else:
        print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
