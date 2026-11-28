import json

from tooluse.generate_data import generate
from tooluse.study_rollout import State, evaluate_tasks


class Tokenizer:
    eos_token_id = 999999

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"] + messages[1]["content"]

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(chr(x) for x in ids if x != self.eos_token_id)


def test_eight_requests_then_final_opportunity():
    task = list(generate("validation", 2))[1]
    tokenizer = Tokenizer()
    state = State(task, tokenizer, 8, "test")
    request = json.dumps(dict(name="lookup", arguments=task["oracle_lookups"][0]))
    text = "<tool_call>" + request + "</tool_call>"
    # Character-token fixture needs a compact decoder; enforce real orchestration separately.
    tokenizer.decode = lambda ids, **kwargs: text if ids == [1] else '{"final_answer":"0"}'
    for _ in range(8):
        state.consume([1])
    assert state.env.charged_calls == 8
    assert state.final_only()
    state.consume([2])
    assert state.env.finished
    assert state.env.summary()["duplicate_calls"] == 7


def test_batched_failures_remain_and_budget_zero_denies():
    tokenizer = Tokenizer()
    tokenizer.decode = (
        lambda ids, **kwargs: '<tool_call>{"name":"lookup","arguments":{}}</tool_call>'
    )
    tasks = list(generate("validation", 5))
    records = list(
        evaluate_tasks(
            tasks, tokenizer, lambda contexts, allowance: [[1] for _ in contexts], 0, "test"
        )
    )
    assert len(records) == 5
    assert all(r["summary"]["charged_calls"] == 0 for r in records)
    assert all(r["summary"]["denied_calls"] == 1 for r in records)
    assert all(r["summary"]["correct"] == 0 for r in records)
