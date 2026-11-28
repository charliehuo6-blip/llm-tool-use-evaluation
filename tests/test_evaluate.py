import pytest

from tooluse.evaluate import readiness, run_episode
from tooluse.generate_data import generate


class Tokenizer:
    eos_token_id = 9

    def apply_chat_template(self, messages, **kwargs):
        assert set(messages[1]) == {"role", "content"}
        return "prompt"

    def decode(self, ids, **kwargs):
        return "malformed"

    def encode(self, text, **kwargs):
        return [3]


def test_failures_retained_and_final_budget_reserved():
    allowances = []

    def generate_tokens(context, allowance):
        allowances.append(allowance)
        return [8] * allowance

    row = run_episode(next(generate("validation", 1)), Tokenizer(), generate_tokens, "test")
    assert allowances == [128, 128, 128, 64, 64]
    assert row["summary"]["model_generated_tokens"] == 512
    assert row["summary"]["correct"] == 0
    assert row["summary"]["termination_reason"] == "final_opportunity_exhausted"
    assert row["turns"][-1]["final_only"] is True


def test_gate_keeps_no_call_failures_in_denominator():
    rows = [
        dict(
            summary=dict(family_id="B", correct=True),
            events=[dict(tool="lookup", valid=True, status="success")],
        )
        for _ in range(4)
    ]
    rows.append(dict(summary=dict(family_id="B", correct=False), events=[]))
    assert readiness(rows)["sft_triggered"] is False
    rows.append(dict(summary=dict(family_id="B", correct=False), events=[]))
    assert readiness(rows)["sft_triggered"] is True
    with pytest.raises(ValueError):
        readiness([])
