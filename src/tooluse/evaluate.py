"""Offline greedy Qwen validation; no test-set inference or paid services."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from tooluse.audit import audit_bundle, canonical_json, task_digest
from tooluse.environment import Episode
from tooluse.metrics import summarize
from tooluse.prepare import read_bank
from tooluse.qwen_protocol import dispatch_turn, feedback_suffix, parse_turn
from tooluse.tools import TOOL_SCHEMAS

SYSTEM = (
    "Use tools for hidden records. After getting enough information, answer only "
    '{"final_answer":"number"}. You may calculate mentally. Do not invent records. '
    "Tool call budget: 8."
)
PROTOCOL = dict(
    system=SYSTEM,
    budget=8,
    seed=42,
    do_sample=False,
    max_model_tokens=512,
    per_turn_tokens=128,
    final_reserve=64,
    regular_turns=4,
    context_limit=2048,
    batch_size=1,
    gate="Family B: valid lookup task rate < 0.8 OR accuracy < 0.5",
)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def readiness(records):
    rows = [r for r in records if r["summary"]["family_id"] == "B"]
    if not rows:
        raise ValueError("Family B required")
    valid = sum(any(e["tool"] == "lookup" and e["valid"] for e in r["events"]) for r in rows)
    success = sum(
        any(e["tool"] == "lookup" and e["status"] == "success" for e in r["events"]) for r in rows
    )
    correct = sum(r["summary"]["correct"] for r in rows)
    return dict(
        tasks=len(rows),
        valid_lookup_tasks=valid,
        successful_lookup_tasks=success,
        correct=correct,
        valid_lookup_task_rate=valid / len(rows),
        accuracy=correct / len(rows),
        sft_triggered=valid / len(rows) < 0.8 or correct / len(rows) < 0.5,
    )


def run_episode(task, tokenizer, generate, run_id):
    env = Episode(task, 8, run_id=run_id, episode_id=task["task_id"])
    prompt = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": env.model_input()["question"]},
        ],
        tools=TOOL_SCHEMAS,
        tokenize=False,
        add_generation_prompt=True,
    )
    context = tokenizer.encode(prompt, add_special_tokens=False)
    turns = []
    generated = cumulative = peak = 0
    started = time.perf_counter()
    for turn in range(5):
        final_only = env.remaining == 0 or turn == 4 or generated >= 448
        allowance = min(128, 512 - generated - (0 if final_only else 64))
        if len(context) + allowance > 2048:
            env.finish(reason="context_limit")
            break
        cumulative += len(context)
        peak = max(peak, len(context))
        ids = generate(context, allowance)
        if not ids or len(ids) > allowance:
            raise RuntimeError("invalid generation length")
        generated += len(ids)
        context.extend(ids)
        text = tokenizer.decode(ids, skip_special_tokens=True)
        responses = dispatch_turn(env, parse_turn(text), final_only=final_only)
        turns.append(dict(model_text=text, token_ids=ids, final_only=final_only))
        if env.finished:
            break
        if final_only:
            env.finish(reason="final_opportunity_exhausted")
            break
        suffix = feedback_suffix(
            responses,
            final_next=env.remaining == 0 or turn + 1 == 4 or generated >= 448,
            missing_eos=ids[-1] != tokenizer.eos_token_id,
        )
        context.extend(tokenizer.encode(suffix, add_special_tokens=False))
    if not env.finished:
        env.finish(reason="turn_limit")
    summary = env.summary()
    summary.update(
        model_generated_tokens=generated,
        prompt_and_tool_tokens=cumulative,
        peak_context_tokens=peak,
        elapsed_ms=1000 * (time.perf_counter() - started),
    )
    return dict(summary=summary, events=env.events, turns=turns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "data", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")
    bank, _ = read_bank(args.data)
    tasks = bank["validation"]
    for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[key] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    torch.set_num_threads(4)
    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    model.eval()
    with (args.checkpoint / "model.safetensors").open("rb") as stream:
        base_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    protocol = dict(
        PROTOCOL,
        tools=TOOL_SCHEMAS,
        chat_template=tokenizer.chat_template,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    args.output.mkdir(parents=True)
    write_json(args.output / "protocol.json", protocol)
    write_json(args.output / "selected_tasks.json", tasks)
    bundle = dict(
        kind="model_evaluation",
        condition="M0",
        training_seed=0,
        evaluation_seed=42,
        budget=8,
        protocol_sha256=hashlib.sha256(canonical_json(protocol).encode()).hexdigest(),
        initial_checkpoint_sha256=base_hash,
        checkpoint_sha256=base_hash,
        dataset_sha256=task_digest(tasks),
        run_id=args.output.name,
        split="validation",
        episodes=[],
        missing=[],
    )

    def generate(context, allowance):
        inputs = torch.tensor([context], device="cuda")
        with torch.inference_mode():
            output = model.generate(
                input_ids=inputs,
                attention_mask=torch.ones_like(inputs),
                max_new_tokens=allowance,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                disable_compile=True,
                cache_implementation="dynamic",
            )
        return output[0, len(context) :].tolist()

    try:
        for task in tasks:
            record = run_episode(task, tokenizer, generate, args.output.name)
            bundle["episodes"].append(record)
            with (args.output / "rollouts.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record) + "\n")
            row = record["summary"]
            print(
                f"{len(bundle['episodes'])}/{len(tasks)} {row['family_id']} "
                f"correct={row['correct']} calls={row['charged_calls']}",
                flush=True,
            )
    finally:
        seen = {r["summary"]["task_id"] for r in bundle["episodes"]}
        bundle["missing"] = [
            dict(task_id=t["task_id"], reason="run interrupted")
            for t in tasks
            if t["task_id"] not in seen
        ]
        write_json(args.output / "bundle.json", bundle)
        write_json(args.output / "audit.json", audit_bundle(bundle, tasks))
    rows = [r["summary"] for r in bundle["episodes"]]
    write_json(
        args.output / "metrics.json",
        dict(
            overall=summarize(rows),
            single_lookup_gate=readiness(bundle["episodes"]),
            families={f: summarize([r for r in rows if r["family_id"] == f]) for f in "ABCDE"},
            scope="development validation only; no formal test results",
        ),
    )


if __name__ == "__main__":
    main()
