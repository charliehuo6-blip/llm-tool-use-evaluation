"""GPU evaluation for frozen local pilots and development validation."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import time
from pathlib import Path

from tooluse.audit import audit_bundle, canonical_json, task_digest
from tooluse.evaluate import write_json
from tooluse.metrics import summarize
from tooluse.prepare import read_bank
from tooluse.study_rollout import PROTOCOL, evaluate_tasks


def digest_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "data", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument(
        "--condition", choices=["M0", "M0-SFT", "R1", "R2", "R3", "R4"], required=True
    )
    args = parser.parse_args()
    if (args.condition == "M0") == bool(args.adapter):
        parser.error("M0 requires no adapter; all other conditions require an adapter")
    if args.output.exists():
        parser.error("new output directory required")
    bank, _ = read_bank(args.data)
    frozen = json.loads(args.freeze.read_text()) if args.freeze else None
    if frozen:
        jobs = frozen["evaluation_jobs"]
        for filename, expected in frozen["evaluation_sources"].items():
            if digest_file(filename) != expected:
                raise ValueError("frozen evaluation source changed: " + filename)
    else:
        jobs = [
            dict(split="validation", budget=8, task_ids=[t["task_id"] for t in bank["validation"]])
        ]
    for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[key] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(42)
    torch.set_num_threads(4)
    base_hash = digest_file(args.checkpoint / "model.safetensors")
    adapter_hash = digest_file(args.adapter / "adapter_model.safetensors") if args.adapter else None
    checkpoint_hash = hashlib.sha256(canonical_json([base_hash, adapter_hash]).encode()).hexdigest()
    if frozen:
        if base_hash != frozen["base_sha256"]:
            raise ValueError("base weights mismatch")
        initial_hash = (
            checkpoint_hash if args.condition == "M0" else frozen["initial_checkpoint_sha256"]
        )
        if args.condition == "M0-SFT" and adapter_hash != frozen["adapter_sha256"]:
            raise ValueError("SFT baseline differs from shared initialization")
        if args.condition.startswith("R"):
            trained = json.loads((args.adapter.parent / "run_manifest.json").read_text())
            if (
                trained["status"] != "passed"
                or trained["condition"] != args.condition
                or trained["adapter_sha256"] != adapter_hash
                or trained["initial_checkpoint_sha256"] != initial_hash
            ):
                raise ValueError("training/adapter provenance mismatch")
    else:
        initial_hash = checkpoint_hash
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True)
        model = model.merge_and_unload()
    model.eval()
    args.output.mkdir(parents=True)
    protocol = dict(
        PROTOCOL,
        adapter_inference="merged into BF16 base",
        tokenizer_template=tokenizer.chat_template,
        timing="per-episode wall time includes batch scheduling",
    )
    protocol_hash = hashlib.sha256(canonical_json(protocol).encode()).hexdigest()
    write_json(args.output / "protocol.json", protocol)
    runtime = dict(
        status="running",
        condition=args.condition,
        base_sha256=base_hash,
        adapter_sha256=adapter_hash,
        checkpoint_sha256=checkpoint_hash,
        initial_checkpoint_sha256=initial_hash,
        packages={p: importlib.metadata.version(p) for p in ("torch", "transformers", "peft")},
        gpu=torch.cuda.get_device_name(0),
    )
    write_json(args.output / "runtime.json", runtime)
    started = time.perf_counter()

    def generate_batch(contexts, allowance):
        width = max(map(len, contexts))
        pad = tokenizer.pad_token_id
        inputs = torch.tensor([[pad] * (width - len(c)) + c for c in contexts], device="cuda")
        attention = torch.tensor(
            [[0] * (width - len(c)) + [1] * len(c) for c in contexts], device="cuda"
        )
        with torch.inference_mode():
            output = model.generate(
                input_ids=inputs,
                attention_mask=attention,
                max_new_tokens=allowance,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad,
                eos_token_id=tokenizer.eos_token_id,
                disable_compile=True,
                cache_implementation="dynamic",
            )
        result = []
        for row in output[:, width:].tolist():
            if tokenizer.eos_token_id in row:
                row = row[: row.index(tokenizer.eos_token_id) + 1]
            result.append(row)
        return result

    for job in jobs:
        split, budget = job["split"], job["budget"]
        by_id = {t["task_id"]: t for t in bank[split]}
        tasks = [by_id[tid] for tid in job["task_ids"]]
        if frozen and task_digest(tasks) != job["dataset_sha256"]:
            raise ValueError("cohort checksum mismatch")
        folder = args.output / f"{split}-k{budget}"
        folder.mkdir()
        write_json(folder / "selected_tasks.json", tasks)
        bundle = dict(
            kind="model_evaluation",
            condition=args.condition,
            training_seed=0 if args.condition == "M0" else 42,
            evaluation_seed=42,
            budget=budget,
            protocol_sha256=protocol_hash,
            initial_checkpoint_sha256=initial_hash,
            checkpoint_sha256=checkpoint_hash,
            dataset_sha256=task_digest(tasks),
            run_id=args.output.name + "-" + folder.name,
            split=split,
            episodes=[],
            missing=[],
        )
        try:
            for record in evaluate_tasks(
                tasks, tokenizer, generate_batch, budget, bundle["run_id"]
            ):
                bundle["episodes"].append(record)
                with (folder / "rollouts.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record) + "\n")
                if len(bundle["episodes"]) % 4 == 0:
                    print(
                        f"{args.condition} {folder.name} {len(bundle['episodes'])}/{len(tasks)}",
                        flush=True,
                    )
        finally:
            seen = {r["summary"]["task_id"] for r in bundle["episodes"]}
            bundle["missing"] = [
                dict(task_id=t["task_id"], reason="infrastructure interruption")
                for t in tasks
                if t["task_id"] not in seen
            ]
            write_json(folder / "bundle.json", bundle)
            write_json(folder / "audit.json", audit_bundle(bundle, tasks))
        rows = [r["summary"] for r in bundle["episodes"]]
        write_json(
            folder / "metrics.json",
            dict(
                overall=summarize(rows),
                families={f: summarize([r for r in rows if r["family_id"] == f]) for f in "ABCDE"},
            ),
        )
    runtime.update(
        status="completed",
        elapsed_seconds=time.perf_counter() - started,
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    write_json(args.output / "runtime.json", runtime)


if __name__ == "__main__":
    main()
