"""Evaluate an SFT adapter under the exact completed raw-baseline protocol."""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

import tooluse.evaluate as evaluation
from tooluse.audit import audit_bundle, canonical_json
from tooluse.metrics import summarize
from tooluse.prepare import read_bank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "data", "baseline", "sft", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")
    bank, _ = read_bank(args.data)
    tasks = bank["validation"]
    baseline = json.loads((args.baseline / "bundle.json").read_text())
    protocol = json.loads((args.baseline / "protocol.json").read_text())
    sft = json.loads((args.sft / "manifest.json").read_text())
    if not audit_bundle(baseline, tasks)["complete"] or sft["status"] != "completed":
        raise ValueError("complete baseline and SFT required")
    if baseline["condition"] != "M0" or sft["base_sha256"] != baseline["checkpoint_sha256"]:
        raise ValueError("initial checkpoint mismatch")
    source_hash = hashlib.sha256(Path(evaluation.__file__).read_bytes()).hexdigest()
    if protocol["source_sha256"] != source_hash:
        raise ValueError("evaluation source changed since baseline")
    if hashlib.sha256(canonical_json(protocol).encode()).hexdigest() != baseline["protocol_sha256"]:
        raise ValueError("protocol mismatch")
    with (args.checkpoint / "model.safetensors").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != baseline["checkpoint_sha256"]:
            raise ValueError("base weights mismatch")
    set_seed(42)
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(model, args.sft / "adapter", local_files_only=True)
    model.eval()
    with (args.sft / "adapter/adapter_model.safetensors").open("rb") as stream:
        adapter_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    args.output.mkdir(parents=True)
    evaluation.write_json(args.output / "protocol.json", protocol)
    evaluation.write_json(args.output / "selected_tasks.json", tasks)
    bundle = dict(
        baseline,
        condition="M0-SFT",
        training_seed=42,
        checkpoint_sha256=adapter_hash,
        run_id=args.output.name,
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
            record = evaluation.run_episode(task, tokenizer, generate, args.output.name)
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
        evaluation.write_json(args.output / "bundle.json", bundle)
        evaluation.write_json(args.output / "audit.json", audit_bundle(bundle, tasks))
    rows = [r["summary"] for r in bundle["episodes"]]
    evaluation.write_json(
        args.output / "metrics.json",
        dict(
            overall=summarize(rows),
            single_lookup_gate=evaluation.readiness(bundle["episodes"]),
            families={f: summarize([r for r in rows if r["family_id"] == f]) for f in "ABCDE"},
            scope="development validation only; no formal test results",
        ),
    )


if __name__ == "__main__":
    main()
