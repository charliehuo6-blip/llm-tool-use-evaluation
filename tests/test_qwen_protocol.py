import pytest

from tooluse.environment import Episode
from tooluse.generate_data import generate
from tooluse.qwen_protocol import dispatch_turn, feedback_suffix, parse_turn


def test_native_parallel_calls_charge_each_request():
    task = list(generate("train", 2))[1]
    env = Episode(task, 1)
    parsed = parse_turn(
        '<tool_call>{"name":"unknown","arguments":{}}</tool_call>'
        '<tool_call>{"name":"lookup","arguments":{}}</tool_call>'
    )
    responses = dispatch_turn(env, parsed)
    assert [r["status"] for r in responses] == ["invalid", "denied"]
    assert env.charged_calls == 1


@pytest.mark.parametrize(
    "text",
    [
        "answer: 12",
        '{"final_answer":12}',
        "<tool_call>{}</tool_call><tool_call>",
        "The result was 12, so 13.",
    ],
)
def test_no_numeric_transcript_extraction(text):
    assert parse_turn(text)["kind"] == "parse_error"


def test_final_answer_remains_possible_after_denial():
    env = Episode(next(generate("train", 1)), 0)
    dispatch_turn(
        env, parse_turn('<tool_call>{"name":"lookup","arguments":{}}</tool_call>'), final_only=True
    )
    dispatch_turn(env, parse_turn('{"final_answer":"12"}'), final_only=True)
    assert env.finished and env.charged_calls == 0


def test_feedback_has_qwen_tool_and_final_structure():
    suffix = feedback_suffix([{"result": "12"}], final_next=True, missing_eos=True)
    assert suffix.startswith("<|im_end|>\n<|im_start|>user\n<tool_response>")
    assert suffix.endswith("<|im_end|>\n<|im_start|>assistant\n")
    assert "disabled" in suffix
