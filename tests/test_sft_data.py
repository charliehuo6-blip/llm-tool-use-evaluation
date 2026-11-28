import pytest

from tooluse.generate_data import generate
from tooluse.sft_data import supervised_example


class CharacterTokenizer:
    eos_token_id = 999999

    def apply_chat_template(self, messages, **kwargs):
        return "PROMPT:" + messages[-1]["content"]

    def encode(self, text, **kwargs):
        return list(map(ord, text))


def test_sft_masks_prompt_and_tool_results():
    task = list(generate("train", 2))[1]
    example = supervised_example(task, CharacterTokenizer())
    assert len(example["input_ids"]) == len(example["labels"])
    visible = "".join(chr(x) for x in example["labels"] if x not in (-100, 999999))
    assert "<tool_call>" in visible
    assert "final_answer" in visible
    assert "<tool_response>" not in visible
    assert "remaining_budget" not in visible
    assert "PROMPT:" not in visible
    with pytest.raises(ValueError):
        supervised_example(next(generate("validation", 1)), CharacterTokenizer())
