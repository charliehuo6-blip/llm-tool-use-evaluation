"""Strict Qwen tool-call/final parsing shared by local model probes."""

import json
import re

CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def parse_turn(text):
    calls = CALL.findall(text)
    if calls:
        if len(calls) != text.count("<tool_call>") or len(calls) != text.count("</tool_call>"):
            return {"kind": "parse_error", "raw": text}
        parsed = []
        for raw in calls:
            try:
                call = json.loads(raw)
            except ValueError:
                parsed.append({"parse_error": raw})
                continue
            if not isinstance(call, dict) or not isinstance(call.get("name"), str):
                parsed.append({"parse_error": raw})
            else:
                parsed.append({"name": call["name"], "arguments": call.get("arguments")})
        return {"kind": "tool_calls", "calls": parsed}
    try:
        final = json.loads(text.strip())
    except ValueError:
        return {"kind": "parse_error", "raw": text}
    if (
        isinstance(final, dict)
        and set(final) == {"final_answer"}
        and isinstance(final["final_answer"], str)
    ):
        return {"kind": "final", "answer": final["final_answer"]}
    return {"kind": "parse_error", "raw": text}


def dispatch_turn(env, parsed, *, final_only=False):
    if parsed["kind"] == "final":
        env.finish(parsed["answer"])
        return []
    responses = []
    if parsed["kind"] == "tool_calls":
        for call in parsed["calls"]:
            if "parse_error" in call:
                env.parse_error(call["parse_error"])
                responses.append({"error": "Malformed tool request; use the provided schema."})
            else:
                responses.append(env.call(call["name"], call["arguments"], final_only=final_only))
    else:
        env.parse_error(parsed["raw"])
        responses.append({"error": 'Use a tool_call block or {"final_answer":"value"}.'})
    return responses


def feedback_suffix(responses, *, final_next, missing_eos=False):
    # Matches the pinned Qwen2.5 template's tool-response wrapper. Inserted tokens
    # are environment context, never sampled policy actions or policy-loss targets.
    parts = ["<|im_end|>" if missing_eos else "", "\n<|im_start|>user"]
    for response in responses:
        parts.append(
            "\n<tool_response>\n" + json.dumps(response, sort_keys=True) + "\n</tool_response>"
        )
    if final_next:
        parts.append('\nTool use is now disabled. Return only {"final_answer":"value"}.')
    parts.append("<|im_end|>\n<|im_start|>assistant\n")
    return "".join(parts)
