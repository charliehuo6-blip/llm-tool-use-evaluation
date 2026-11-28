"""Construct train-only oracle demonstrations with explicit assistant-only labels."""

import json

from tooluse.demo import oracle_episode
from tooluse.environment import Episode
from tooluse.evaluate import SYSTEM
from tooluse.qwen_protocol import feedback_suffix
from tooluse.tools import TOOL_SCHEMAS


def supervised_example(task, tokenizer):
    if task["split"] != "train":
        raise ValueError("SFT may only consume training tasks")
    env = Episode(task, 8)
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task["question"]}],
        tools=TOOL_SCHEMAS,
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    labels = [-100] * len(ids)
    for request in task["oracle_lookups"]:
        text = (
            "<tool_call>\n" + json.dumps(dict(name="lookup", arguments=request)) + "\n</tool_call>"
        )
        action = tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
        ids.extend(action)
        labels.extend(action)
        response = env.call("lookup", request)
        feedback = tokenizer.encode(
            feedback_suffix([response], final_next=False), add_special_tokens=False
        )
        ids.extend(feedback)
        labels.extend([-100] * len(feedback))
    oracle = oracle_episode(task)
    if not oracle.summary()["correct"]:
        raise ValueError("oracle failed")
    answer = json.dumps(dict(final_answer=oracle.final_answer))
    action = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
    ids.extend(action)
    labels.extend(action)
    if len(ids) > 2048:
        raise ValueError("refuse silently truncated demonstrations")
    return dict(input_ids=ids, labels=labels)
