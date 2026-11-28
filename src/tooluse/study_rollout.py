"""Fixed-protocol batched evaluation; private worlds stay inside Episode."""

import time
from collections import defaultdict

from tooluse.environment import Episode
from tooluse.qwen_protocol import dispatch_turn, feedback_suffix, parse_turn
from tooluse.tools import TOOL_SCHEMAS

PROTOCOL = dict(
    version=1,
    model_tokens=512,
    turn_tokens=96,
    final_reserve=64,
    regular_turns=8,
    context_tokens=2048,
    batch_size=4,
    greedy=True,
    system="Use tools for hidden records. After getting enough information, answer "
    'only {"final_answer":"number"}. You may calculate mentally. '
    "Do not invent records.",
)


class State:
    def __init__(self, task, tokenizer, budget, run_id):
        self.env = Episode(task, budget, run_id=run_id, episode_id=task["task_id"])
        self.tokenizer = tokenizer
        system = PROTOCOL["system"] + f" Tool call budget: {budget}."
        if budget == 0:
            system += " Tool use is disabled. Return only the final answer JSON."
        prompt = tokenizer.apply_chat_template(
            [
                dict(role="system", content=system),
                dict(role="user", content=self.env.model_input()["question"]),
            ],
            tools=TOOL_SCHEMAS,
            tokenize=False,
            add_generation_prompt=True,
        )
        self.context = tokenizer.encode(prompt, add_special_tokens=False)
        self.generated = self.cumulative = self.peak = 0
        self.turns = []
        self.started = time.perf_counter()

    def final_only(self):
        return (
            self.env.remaining == 0
            or len(self.turns) >= PROTOCOL["regular_turns"]
            or self.generated >= PROTOCOL["model_tokens"] - PROTOCOL["final_reserve"]
        )

    def allowance(self):
        remaining = PROTOCOL["model_tokens"] - self.generated
        return min(
            PROTOCOL["turn_tokens"],
            remaining - (0 if self.final_only() else PROTOCOL["final_reserve"]),
        )

    def consume(self, ids):
        if not ids or len(ids) > self.allowance():
            raise ValueError("invalid backend token count")
        final_only = self.final_only()
        self.cumulative += len(self.context)
        self.peak = max(self.peak, len(self.context))
        self.context.extend(ids)
        self.generated += len(ids)
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        responses = dispatch_turn(self.env, parse_turn(text), final_only=final_only)
        self.turns.append(dict(model_text=text, token_ids=ids, final_only=final_only))
        if self.env.finished:
            return
        if final_only:
            self.env.finish(reason="final_opportunity_exhausted")
            return
        suffix = feedback_suffix(
            responses,
            final_next=self.final_only(),
            missing_eos=ids[-1] != self.tokenizer.eos_token_id,
        )
        self.context.extend(self.tokenizer.encode(suffix, add_special_tokens=False))

    def result(self):
        summary = self.env.summary()
        summary.update(
            model_generated_tokens=self.generated,
            prompt_and_tool_tokens=self.cumulative,
            peak_context_tokens=self.peak,
            elapsed_ms=1000 * (time.perf_counter() - self.started),
        )
        return dict(summary=summary, events=self.env.events, turns=self.turns)


def evaluate_tasks(tasks, tokenizer, generate_batch, budget, run_id):
    for start in range(0, len(tasks), PROTOCOL["batch_size"]):
        states = [
            State(t, tokenizer, budget, run_id)
            for t in tasks[start : start + PROTOCOL["batch_size"]]
        ]
        pending = states[:]
        records = {}
        while pending:
            groups = defaultdict(list)
            for state in pending:
                allowance = state.allowance()
                if len(state.context) + allowance > PROTOCOL["context_tokens"]:
                    state.env.finish(reason="context_limit")
                else:
                    groups[allowance].append(state)
            for allowance, group in groups.items():
                sequences = generate_batch([s.context for s in group], allowance)
                if len(sequences) != len(group):
                    raise ValueError("batch cardinality mismatch")
                for state, ids in zip(group, sequences, strict=True):
                    state.consume(ids)
            for state in pending:
                if state.env.finished:
                    records[state.env.episode_id] = state.result()
            pending = [s for s in pending if not s.env.finished]
        for state in states:
            yield records[state.env.episode_id]
