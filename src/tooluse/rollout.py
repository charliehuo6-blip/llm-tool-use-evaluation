"""CPU protocol runner. Model adapters must supply token-bounded outputs.

This is not a TRL integration or a training implementation. The final-only turn
is reserved within the total generation token allowance, not added for free.
"""

import json
from dataclasses import dataclass

from tooluse.environment import Episode


@dataclass(frozen=True)
class Generation:
    text: str
    generated_tokens: int
    context_tokens: int


def run(
    task,
    budget,
    policy,
    *,
    max_turns=10,
    max_generated_tokens=1536,
    final_reserve=128,
    max_context_tokens=4096,
    run_id="local",
    episode_id="0",
):
    if not 0 < final_reserve < max_generated_tokens or max_turns < 1:
        raise ValueError("invalid rollout limits")
    env = Episode(task, budget, run_id=run_id, episode_id=episode_id)
    transcript = [{"role": "user", "content": json.dumps(env.model_input(), sort_keys=True)}]
    generated = 0
    context_total = 0
    peak_context = 0
    for turn in range(max_turns + 1):
        final_only = (
            env.remaining == 0
            or turn == max_turns
            or generated >= max_generated_tokens - final_reserve
        )
        available = max_generated_tokens - generated
        limit = available if final_only else available - final_reserve
        output = policy(transcript, final_only=final_only, max_new_tokens=limit)
        if (
            not isinstance(output, Generation)
            or type(output.generated_tokens) is not int
            or type(output.context_tokens) is not int
            or not 0 < output.generated_tokens <= limit
            or output.context_tokens < 0
        ):
            raise ValueError("policy violated generation accounting contract")
        generated += output.generated_tokens
        context_total += output.context_tokens
        peak_context = max(peak_context, output.context_tokens)
        if output.context_tokens > max_context_tokens:
            env.finish(reason="context_limit")
            break
        transcript.append({"role": "assistant", "content": output.text})
        try:
            payload = json.loads(output.text)
        except (ValueError, TypeError):
            payload = None
        if (
            isinstance(payload, dict)
            and set(payload) == {"final_answer"}
            and isinstance(payload["final_answer"], str)
        ):
            env.finish(payload["final_answer"])
            break
        if (
            isinstance(payload, dict)
            and set(payload) == {"tool_calls"}
            and isinstance(payload["tool_calls"], list)
            and payload["tool_calls"]
        ):
            for call in payload["tool_calls"]:
                if isinstance(call, dict) and isinstance(call.get("name"), str):
                    response = env.call(call["name"], call.get("arguments"), final_only=final_only)
                else:
                    response = env.parse_error(call)
                transcript.append({"role": "tool", "content": json.dumps(response)})
        else:
            env.parse_error(output.text)
        if final_only:
            env.finish(reason="final_opportunity_exhausted")
            break
    result = env.summary()
    result.update(
        model_generated_tokens=generated,
        prompt_and_tool_tokens=context_total,
        peak_context_tokens=peak_context,
    )
    return result, env.events, transcript
