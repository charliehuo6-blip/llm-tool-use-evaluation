"""Frozen-policy, train-only sampling experiment; no optimizer or test evaluation.

Reuse the archived training rollout exactly. Prefix comparisons share samples;
they are not independent training runs or evidence of downstream improvement.
"""

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from tooluse.audit import canonical_json, task_digest
from tooluse.environment import Episode
from tooluse.prepare import read_bank


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def freeze(previous, output):
    old = read(previous)
    bank, _ = read_bank(old["data_path"])
    rng = random.Random(20261128)
    tasks = []
    for family in "ABCDE":
        pool = sorted(
            (t for t in bank["train"] if t["family_id"] == family), key=lambda t: t["task_id"]
        )
        tasks.extend(rng.sample(pool, 2))
    sources = dict(old["training_sources"])
    sources.update({str(Path(__file__).relative_to(Path.cwd())).replace("\\", "/"): sha(__file__)})
    config = dict(
        kind="fixed_policy_sampling_probe_v1",
        created_utc=datetime.now(timezone.utc).isoformat(),
        model_path=old["model_path"],
        initial_adapter=old["initial_adapter"],
        adapter_sha256=old["adapter_sha256"],
        base_sha256=old["base_sha256"],
        data_path=old["data_path"],
        tasks=tasks,
        task_digest=task_digest(tasks),
        sampling_seeds=[42, 123, 2027],
        samples=8,
        prefixes=[2, 4, 8],
        temperature=1.0,
        model_tokens=512,
        sources=sources,
        repeat_control=dict(task_id=tasks[0]["task_id"], sampling_seed=42),
        primary="R1 within-prompt reward contrast in nested G=2/4/8 prefixes",
        secondary="R2-R4 reward contrast; tokens; same-seed first-block repeat",
        limits="10 train tasks, 3 sampling seeds, fixed SFT policy; no optimizer; no test scores",
    )
    with output.open("x", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2)
        stream.write("\n")
    return {"tasks": len(tasks), "episodes": (len(tasks) * 3 + 1) * 8}


def run(config_path, output):
    # Importing train sets offline flags before any Hugging Face imports.
    from types import SimpleNamespace

    from tooluse import train

    cfg = read(config_path)
    for name, expected in cfg["sources"].items():
        if sha(name) != expected:
            raise ValueError("frozen source mismatch: " + name)
    if sha(Path(cfg["initial_adapter"]) / "adapter_model.safetensors") != cfg["adapter_sha256"]:
        raise ValueError("adapter mismatch")
    bank, _ = read_bank(cfg["data_path"])
    selected = {t["task_id"]: t for t in cfg["tasks"]}
    if task_digest([t for t in bank["train"] if t["task_id"] in selected]) != cfg["task_digest"]:
        raise ValueError("training task mismatch")
    output.mkdir(parents=True, exist_ok=False)
    write(output / "protocol.json", cfg)
    manifest = dict(kind=cfg["kind"], status="running", config_sha256=sha(config_path), blocks=[])
    write(output / "runtime.json", manifest)
    import time
    import traceback

    started = time.perf_counter()
    try:
        torch = train.torch
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("this frozen probe requires local CUDA BF16")
        model_path = Path(cfg["model_path"])
        download = read(model_path / "download_manifest.json")
        for name, info in download["files"].items():
            if sha(model_path / name) != info["sha256"]:
                raise ValueError("base model mismatch: " + name)
        if sha(model_path / "model.safetensors") != cfg["base_sha256"]:
            raise ValueError("base fingerprint mismatch")
        torch.set_num_threads(4)
        tokenizer = train.AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        model = train.AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": "cuda:0"},
        )
        model = train.PeftModel.from_pretrained(
            model, cfg["initial_adapter"], is_trainable=True, local_files_only=True
        )
        # Preserve training adapter dtype, but disable gradients and all updates.
        model.requires_grad_(False)
        model.eval()
        names = {n for n, _ in model.named_parameters()}
        manifest.update(
            parameter_hash_before=train.frozen_hash(model, names),
            gpu=torch.cuda.get_device_name(0),
            packages={
                p: train.importlib.metadata.version(p)
                for p in ("torch", "peft", "trl", "transformers")
            },
            model_training_performed=False,
            paid_services_used=False,
        )
        torch.cuda.reset_peak_memory_stats()
        prompt_tasks = {}
        for task in cfg["tasks"]:
            prompt = tokenizer.apply_chat_template(
                [
                    dict(
                        role="system",
                        content="Use tools for hidden records. After getting enough information, "
                        'answer only {"final_answer":"number"}. You may calculate mentally. '
                        "Do not invent records. "
                        "Tool call budget: 8.",
                    ),
                    dict(role="user", content=task["question"]),
                ],
                tools=train.TOOL_SCHEMAS,
                tokenize=False,
                add_generation_prompt=True,
            )
            prompt_tasks[prompt] = task
        by_task = {t["task_id"]: p for p, t in prompt_tasks.items()}
        rollout = train.InteractiveRollout(
            tokenizer, prompt_tasks, output, "R1", cfg["model_tokens"]
        )
        # Minimal generation context only; this is not a TRL training invocation.
        context = SimpleNamespace(
            model=model,
            num_generations=8,
            args=SimpleNamespace(temperature=cfg["temperature"]),
            accelerator=SimpleNamespace(unwrap_model=lambda m: m),
            state=SimpleNamespace(global_step=0),
        )
        schedule = [
            dict(task_id=t["task_id"], sampling_seed=s, repeat=False)
            for t in cfg["tasks"]
            for s in cfg["sampling_seeds"]
        ]
        schedule.append(dict(**cfg["repeat_control"], repeat=True))
        for i, block in enumerate(schedule):
            context.state.global_step = i
            # Each prompt/seed gets its own deterministic stream; no order-dependent seeding.
            seed_text = f"probe-v1:{block['task_id']}:{block['sampling_seed']}"
            effective_seed = int(hashlib.sha256(seed_text.encode()).hexdigest()[:8], 16)
            train.set_seed(effective_seed)
            before = len(rollout.episodes)
            rollout([by_task[block["task_id"]]] * 8, context)
            manifest["blocks"].append(
                dict(
                    **block,
                    group_id=str(i),
                    effective_seed=effective_seed,
                    episodes=len(rollout.episodes) - before,
                )
            )
            write(output / "runtime.json", manifest)
            print(f"BLOCK {i + 1}/{len(schedule)} complete", flush=True)
        manifest.update(
            parameter_hash_after=train.frozen_hash(model, names),
            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        )
        if manifest["parameter_hash_before"] != manifest["parameter_hash_after"]:
            raise RuntimeError("fixed-policy parameters changed")
        manifest["status"] = "completed"
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        (output / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        manifest["elapsed_seconds"] = time.perf_counter() - started
        write(output / "runtime.json", manifest)
    return manifest


def analyze(folder):
    cfg, runtime = read(folder / "protocol.json"), read(folder / "runtime.json")
    if sha(folder / "protocol.json") != runtime["config_sha256"]:
        raise ValueError("protocol fingerprint mismatch")
    for name, expected in cfg["sources"].items():
        if sha(name) != expected:
            raise ValueError("frozen source mismatch: " + name)
    if runtime["status"] != "completed":
        raise ValueError("incomplete probe")
    if runtime["parameter_hash_before"] != runtime["parameter_hash_after"]:
        raise ValueError("policy changed")
    if task_digest(cfg["tasks"]) != cfg["task_digest"]:
        raise ValueError("task digest mismatch")
    tasks = {t["task_id"]: t for t in cfg["tasks"]}
    rows = [json.loads(s) for s in (folder / "rollouts.jsonl").read_text().splitlines()]
    schedule = [(t["task_id"], s, False) for t in cfg["tasks"] for s in cfg["sampling_seeds"]]
    schedule.append(
        (cfg["repeat_control"]["task_id"], cfg["repeat_control"]["sampling_seed"], True)
    )
    if [(b["task_id"], b["sampling_seed"], b["repeat"]) for b in runtime["blocks"]] != schedule:
        raise ValueError("schedule mismatch")
    if len(rows) != len(schedule) * 8 or len({r["summary"]["episode_id"] for r in rows}) != len(
        rows
    ):
        raise ValueError("incomplete or duplicated episodes")
    groups = []
    for i, block in enumerate(runtime["blocks"]):
        members = [r for r in rows if r["summary"]["group_id"] == str(i)]
        if len(members) != 8 or any(r["summary"]["task_id"] != block["task_id"] for r in members):
            raise ValueError("block membership mismatch")
        for row in members:
            s = row["summary"]
            task = tasks[s["task_id"]]
            if task["split"] != "train":
                raise ValueError("non-train task")
            env = Episode(
                task, s["budget"], run_id=s["run_id"], episode_id=s["episode_id"], group_id=str(i)
            )
            for event in row["events"]:
                if event["status"] == "parse_error":
                    env.parse_error(event["arguments"]["raw"])
                else:
                    env.call(
                        event["tool"],
                        event["arguments"],
                        final_only=event["denial_reason"] == "final_only",
                    )
                if canonical_json(env.events[-1]) != canonical_json(event):
                    raise ValueError("event replay mismatch")
            env.finish(s["final_answer"], s["termination_reason"])
            if canonical_json(env.summary()) != canonical_json({k: s[k] for k in env.summary()}):
                raise ValueError("reward replay mismatch")
            mask = row["policy_loss_mask"]
            if (
                len(mask) != len(row["completion_ids"])
                or any(type(v) is not int or v not in (0, 1) for v in mask)
                or sum(mask) != s["model_generated_tokens"]
                or mask.count(0) != s["environment_tokens"]
                or sum(t["generated_tokens"] for t in row["turns"]) != sum(mask)
            ):
                raise ValueError("token mask mismatch")
        if block["repeat"]:
            original = [r for r in rows if r["summary"]["group_id"] == "0"]
            repeat_equal = all(
                a["completion_ids"] == b["completion_ids"]
                and a["policy_loss_mask"] == b["policy_loss_mask"]
                for a, b in zip(original, members, strict=True)
            )
            continue
        for condition in ["R1", "R2", "R3", "R4"]:
            for g in cfg["prefixes"]:
                prefix = members[:g]
                rewards = [r["summary"]["rewards"][condition] for r in prefix]
                if not all(math.isfinite(v) for v in rewards):
                    raise ValueError("nonfinite reward")
                groups.append(
                    dict(
                        task_id=block["task_id"],
                        seed=block["sampling_seed"],
                        condition=condition,
                        group_size=g,
                        contrast=len(set(rewards)) > 1,
                        rewards=rewards,
                        tokens=sum(r["summary"]["model_generated_tokens"] for r in prefix),
                    )
                )
    summaries = []
    for condition in ["R1", "R2", "R3", "R4"]:
        for g in cfg["prefixes"]:
            selected = [r for r in groups if r["condition"] == condition and r["group_size"] == g]
            informative = sum(r["contrast"] for r in selected)
            tokens = sum(r["tokens"] for r in selected)
            summaries.append(
                dict(
                    condition=condition,
                    group_size=g,
                    informative_blocks=informative,
                    total_blocks=len(selected),
                    generated_tokens=tokens,
                    tokens_per_informative_block=tokens / informative if informative else None,
                    by_seed={
                        str(s): sum(r["contrast"] for r in selected if r["seed"] == s)
                        for s in cfg["sampling_seeds"]
                    },
                )
            )
    return dict(
        kind="audited_fixed_policy_sampling_probe",
        episodes_replayed=len(rows),
        unique_tasks=len(tasks),
        family_counts=dict(Counter(t["family_id"] for t in tasks.values())),
        same_seed_repeat_token_identical=repeat_equal,
        parameters_unchanged=True,
        summaries=summaries,
        groups=groups,
        limitations=[
            "Nested prefixes share samples; 30 blocks are not 30 independent tasks.",
            "Monotonic contrast with G is built into nested prefixes; magnitude is descriptive.",
            "No gradients or optimizer steps measured; contrast is not proof of an update.",
            "One repeat check cannot explain cross-run R3/R4 variability.",
            "Training tasks seen by SFT; not a held-out capability benchmark.",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "run", "analyze"])
    parser.add_argument("--config", type=Path, default=Path("configs/sampling-probe-v1.json"))
    parser.add_argument("--previous", type=Path, default=Path("configs/local-g8-v2.json"))
    parser.add_argument("--run", type=Path, default=Path("experiments/sampling-probe-v1"))
    args = parser.parse_args()
    if args.action == "freeze":
        result = freeze(args.previous, args.config)
    elif args.action == "run":
        result = run(args.config, args.run)
    else:
        result = analyze(args.run)
        with (args.run / "analysis.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("groups", "blocks")}, indent=2))


if __name__ == "__main__":
    main()
