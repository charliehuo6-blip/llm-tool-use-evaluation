"""Frozen local Qwen + LoRA + TRL GRPO pilot; no cloud or paid API calls.

Requires a separately installed GPU environment and locally downloaded pinned model.
All reward conditions load the same SFT adapter and use the same prompt schedule.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

# No implicit model downloads, online experiment tracking, or home-directory caches.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from datasets import Dataset
from peft import PeftModel, get_peft_model_state_dict
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
from trl import GRPOConfig, GRPOTrainer

from tooluse.audit import task_digest
from tooluse.environment import Episode
from tooluse.prepare import read_bank
from tooluse.qwen_protocol import dispatch_turn, feedback_suffix, parse_turn
from tooluse.tools import TOOL_SCHEMAS

REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def tensor_hash(tensor):
    raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def frozen_hash(model, names):
    h = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if name in names:
            h.update(name.encode())
            h.update(tensor_hash(parameter).encode())
    return h.hexdigest()


class InteractiveRollout:
    def __init__(self, tokenizer, prompt_tasks, output, condition, max_model_tokens=256):
        self.tokenizer, self.prompt_tasks, self.output = tokenizer, prompt_tasks, output
        self.condition = condition
        self.max_model_tokens = max_model_tokens
        self.episodes = []
        self.groups = []
        self.reward_calls = 0
        self.generation_seconds = 0.0

    def __call__(self, prompts, trainer):
        # Verified TRL 1.19 map-dataset sampler already repeats each prompt G times.
        if len(prompts) % trainer.num_generations:
            raise RuntimeError("rollout batch is not divisible by G")
        task_ids = [self.prompt_tasks[p]["task_id"] for p in prompts]
        for start in range(0, len(prompts), trainer.num_generations):
            group = task_ids[start : start + trainer.num_generations]
            if len(set(group)) != 1:
                raise RuntimeError("GRPO group contains different tasks")
            self.groups.append({"step": trainer.state.global_step, "task_ids": group})
        prompt_ids, completion_ids, masks, summaries = [], [], [], []
        model = trainer.accelerator.unwrap_model(trainer.model)
        was_training = model.training
        checkpointing = model.is_gradient_checkpointing
        model.eval()
        if checkpointing:
            model.gradient_checkpointing_disable()
        start_time = time.perf_counter()
        try:
            with torch.no_grad():
                for prompt in prompts:
                    episode_started = time.perf_counter()
                    initial = self.tokenizer.encode(prompt, add_special_tokens=False)
                    env = Episode(
                        self.prompt_tasks[prompt],
                        8,
                        run_id=self.output.name,
                        episode_id=str(len(self.episodes)),
                        group_id=str(len(self.groups) - 1),
                    )
                    ids, mask, turns = [], [], []
                    generated, cumulative_input, peak_context = 0, 0, 0
                    final_reserve = min(64, self.max_model_tokens // 4)
                    turn_cap = min(96, self.max_model_tokens // 2)
                    for turn in range(9):
                        final_only = (
                            env.remaining == 0
                            or turn == 8
                            or generated >= self.max_model_tokens - final_reserve
                        )
                        allowance = self.max_model_tokens - generated
                        allowance = min(
                            turn_cap, allowance if final_only else allowance - final_reserve
                        )
                        context = initial + ids
                        if len(context) + allowance > 1536:
                            env.finish(reason="context_limit")
                            break
                        inputs = torch.tensor([context], device="cuda")
                        cumulative_input += len(context)
                        peak_context = max(peak_context, len(context))
                        turn_started = time.perf_counter()
                        sequence = model.generate(
                            input_ids=inputs,
                            attention_mask=torch.ones_like(inputs),
                            max_new_tokens=allowance,
                            do_sample=True,
                            temperature=trainer.args.temperature,
                            top_p=1.0,
                            top_k=0,
                            pad_token_id=self.tokenizer.pad_token_id,
                            eos_token_id=self.tokenizer.eos_token_id,
                            use_cache=True,
                            disable_compile=True,
                            cache_implementation="dynamic",
                        )
                        new_ids = sequence[0, len(context) :].tolist()
                        del inputs, sequence
                        ids.extend(new_ids)
                        mask.extend([1] * len(new_ids))
                        generated += len(new_ids)
                        text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
                        parsed = parse_turn(text)
                        responses = dispatch_turn(env, parsed, final_only=final_only)
                        turns.append(
                            {
                                "turn": turn,
                                "final_only": final_only,
                                "model_text": text,
                                "generated_tokens": len(new_ids),
                                "elapsed_seconds": time.perf_counter() - turn_started,
                            }
                        )
                        if env.finished:
                            break
                        if final_only:
                            env.finish(reason="final_opportunity_exhausted")
                            break
                        next_final = (
                            env.remaining == 0
                            or turn + 1 == 8
                            or generated >= self.max_model_tokens - final_reserve
                        )
                        suffix = feedback_suffix(
                            responses,
                            final_next=next_final,
                            missing_eos=new_ids[-1] != self.tokenizer.eos_token_id,
                        )
                        feedback_ids = self.tokenizer.encode(suffix, add_special_tokens=False)
                        ids.extend(feedback_ids)
                        mask.extend([0] * len(feedback_ids))
                    if not env.finished:
                        env.finish(reason="turn_limit")
                    summary = env.summary()
                    summary.update(
                        model_generated_tokens=generated,
                        prompt_and_tool_tokens=cumulative_input,
                        environment_tokens=mask.count(0),
                        peak_context_tokens=peak_context,
                        elapsed_ms=1000 * (time.perf_counter() - episode_started),
                    )
                    record = {
                        "summary": summary,
                        "events": env.events,
                        "turns": turns,
                        "completion_ids": ids,
                        "policy_loss_mask": mask,
                    }
                    self.episodes.append(record)
                    with (self.output / "rollouts.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(record, allow_nan=False) + "\n")
                    prompt_ids.append(initial)
                    completion_ids.append(ids)
                    masks.append(mask)
                    summaries.append(summary)
                    print(
                        f"rollout {summary['episode_id']}: C={summary['correct']} "
                        f"N={summary['charged_calls']} D={summary['duplicate_calls']} "
                        f"tokens={generated}",
                        flush=True,
                    )
        finally:
            if checkpointing:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            model.train(was_training)
            self.generation_seconds += time.perf_counter() - start_time
        return {
            "prompt_ids": prompt_ids,
            "completion_ids": completion_ids,
            "logprobs": None,
            "env_mask": masks,
            "episode_summary": summaries,
        }

    def terminal_reward(self, completions, episode_summary, **kwargs):
        if len(completions) != len(episode_summary):
            raise RuntimeError("reward hook alignment failure")
        self.reward_calls += len(episode_summary)
        return [row["rewards"][self.condition] for row in episode_summary]


class EvidenceCallback(TrainerCallback):
    def __init__(self, output, started):
        self.output, self.started = output, started
        self.gradient_norms = []
        self.logs = []

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        norms = [
            p.grad.detach().float().norm().item()
            for p in model.parameters()
            if p.requires_grad and p.grad is not None
        ]
        norm = math.sqrt(sum(v * v for v in norms))
        if not math.isfinite(norm):
            raise RuntimeError("nonfinite gradient norm")
        self.gradient_norms.append(norm)

    def on_log(self, args, state, control, logs=None, **kwargs):
        row = {"step": state.global_step, **(logs or {})}
        self.logs.append(row)
        write_json(self.output / "training_logs.json", self.logs)

    def on_step_end(self, args, state, control, **kwargs):
        return control


class MaskAuditedTrainer(GRPOTrainer):
    def __init__(self, *args, **kwargs):
        self.mask_checks = []
        super().__init__(*args, **kwargs)

    def _compute_loss(self, model, inputs):
        mask = inputs.get("tool_mask")
        if mask is None or mask.shape != inputs["completion_mask"].shape:
            raise RuntimeError("tool loss mask missing or misaligned")
        effective = inputs["completion_mask"] * mask
        if not torch.all(effective[mask == 0] == 0):
            raise RuntimeError("environment tokens entered policy loss")
        self.mask_checks.append(
            {
                "environment_tokens_excluded": int((mask == 0).sum()),
                "policy_tokens": int(effective.sum()),
            }
        )
        return super()._compute_loss(model, inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--condition", choices=["R1", "R2", "R3", "R4"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frozen = json.loads(args.config.read_text())
    args.model_path = Path(frozen["model_path"])
    args.seed = frozen["seed"]
    args.steps = frozen["training"]["steps"]
    args.group_size = frozen["training"]["group_size"]
    args.model_tokens = frozen["training"]["model_tokens"]
    args.lora_r = frozen["training"]["lora_r"]
    for filename, expected in frozen["training_sources"].items():
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != expected:
            raise ValueError("frozen training source mismatch: " + filename)
    adapter_path = Path(frozen["initial_adapter"])
    if (
        hashlib.sha256((adapter_path / "adapter_model.safetensors").read_bytes()).hexdigest()
        != frozen["adapter_sha256"]
    ):
        raise ValueError("initial adapter mismatch")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    manifest = {
        "kind": "actual_local_single_seed_reward_pilot",
        "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
        "revision": REVISION,
        "seed": args.seed,
        "condition": args.condition,
        "planned_steps": args.steps,
        "lora_r": args.lora_r,
        "group_size": args.group_size,
        "model_token_limit": args.model_tokens,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "paid_services_used": False,
        "packages": {
            p: importlib.metadata.version(p)
            for p in ("torch", "trl", "transformers", "peft", "accelerate", "datasets")
        },
    }
    write_json(args.output / "run_manifest.json", manifest)
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        download = json.loads((args.model_path / "download_manifest.json").read_text())
        if download["revision"] != REVISION:
            raise ValueError("model revision mismatch")
        for filename, details in download["files"].items():
            with (args.model_path / filename).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != details["sha256"]:
                    raise ValueError(f"model file checksum mismatch: {filename}")
        manifest["download_manifest"] = download
        manifest["gpu"] = torch.cuda.get_device_name(0)
        manifest["cuda"] = torch.version.cuda
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        manifest["dtype"] = str(dtype)
        set_seed(args.seed)
        torch.set_num_threads(4)
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
        tokenizer.padding_side = "left"
        tokenizer.pad_token = tokenizer.eos_token
        manifest["chat_template_sha256"] = hashlib.sha256(
            tokenizer.chat_template.encode()
        ).hexdigest()
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            local_files_only=True,
            dtype=dtype,
            attn_implementation="sdpa",
            device_map={"": "cuda:0"},
        )
        model = PeftModel.from_pretrained(
            model, adapter_path, is_trainable=True, local_files_only=True
        )
        manifest["initial_checkpoint_sha256"] = frozen["initial_checkpoint_sha256"]
        manifest["study_config_sha256"] = hashlib.sha256(args.config.read_bytes()).hexdigest()
        manifest["trainable_parameters"] = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        initial_adapter = {
            k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()
        }
        bank, _ = read_bank(frozen["data_path"])
        tasks = bank["train"]
        if task_digest(tasks) != frozen["train_digest"]:
            raise ValueError("training dataset mismatch")
        prompt_tasks = {}
        for task in tasks:
            messages = [
                {
                    "role": "system",
                    "content": "Use tools for hidden records. After getting enough information, "
                    "answer only "
                    '{"final_answer":"number"}. You may calculate mentally. Do not invent records. '
                    "Tool call budget: 8.",
                },
                {"role": "user", "content": task["question"]},
            ]
            prompt = tokenizer.apply_chat_template(
                messages, tools=TOOL_SCHEMAS, tokenize=False, add_generation_prompt=True
            )
            prompt_tasks[prompt] = task
        manifest["task_bank_sha256"] = hashlib.sha256(
            json.dumps(tasks, sort_keys=True).encode()
        ).hexdigest()
        write_json(args.output / "train_tasks.json", tasks)
        dataset = Dataset.from_list(
            [{"prompt": p, "task_id": t["task_id"]} for p, t in prompt_tasks.items()]
        )
        rollout = InteractiveRollout(
            tokenizer, prompt_tasks, args.output, args.condition, max_model_tokens=args.model_tokens
        )
        callback = EvidenceCallback(args.output, started)
        config = GRPOConfig(
            output_dir=str(args.output / "trainer"),
            max_steps=args.steps,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=args.group_size,
            generation_batch_size=args.group_size,
            num_generations=args.group_size,
            learning_rate=frozen["training"]["learning_rate"],
            max_completion_length=1536,
            beta=0.04,
            temperature=1.0,
            loss_type="grpo",
            bf16=dtype == torch.bfloat16,
            fp16=dtype == torch.float16,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            report_to="none",
            logging_steps=1,
            save_strategy="no",
            optim="adamw_torch",
            dataloader_num_workers=0,
            dataloader_pin_memory=False,
            seed=args.seed,
            data_seed=args.seed,
            disable_tqdm=True,
            mask_truncated_completions=False,
        )
        write_json(args.output / "resolved_config.json", config.to_dict())
        trainer = MaskAuditedTrainer(
            model=model,
            args=config,
            train_dataset=dataset,
            processing_class=tokenizer,
            reward_funcs=rollout.terminal_reward,
            rollout_func=rollout,
            callbacks=[callback],
        )
        # TRL adds a frozen reference adapter at construction. Compare a fixed
        # name set after that setup, rather than hashing differently sized sets.
        manifest["reference_matches_initial_adapter"] = all(
            torch.equal(p, model.get_parameter(name.replace(".default.", ".ref.")))
            for name, p in model.named_parameters()
            if ".default." in name
        )
        if not manifest["reference_matches_initial_adapter"]:
            raise RuntimeError("KL reference differs from the shared SFT initialization")
        frozen_names = {name for name, p in model.named_parameters() if not p.requires_grad}
        if any("lora_" not in name for name, p in model.named_parameters() if p.requires_grad):
            raise RuntimeError("non-LoRA parameters unexpectedly trainable")
        manifest["frozen_parameter_count"] = len(frozen_names)
        manifest["frozen_base_before"] = frozen_hash(model, frozen_names)
        torch.cuda.reset_peak_memory_stats()
        result = trainer.train()
        after = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
        deltas = {
            k: float((after[k].float() - before.float()).abs().max())
            for k, before in initial_adapter.items()
        }
        manifest["actual_steps"] = trainer.state.global_step
        manifest["train_loss"] = float(result.training_loss)
        manifest["gradient_norms"] = callback.gradient_norms
        manifest["adapter_tensors_changed"] = sum(v > 0 for v in deltas.values())
        manifest["max_adapter_abs_change"] = max(deltas.values())
        manifest["frozen_base_after"] = frozen_hash(model, frozen_names)
        manifest["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        manifest["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
        manifest["rollouts"] = len(rollout.episodes)
        manifest["reward_calls"] = rollout.reward_calls
        manifest["model_generated_tokens"] = sum(
            r["summary"]["model_generated_tokens"] for r in rollout.episodes
        )
        manifest["successful_tool_calls"] = sum(
            r["summary"]["successful_calls"] for r in rollout.episodes
        )
        manifest["generation_seconds"] = rollout.generation_seconds
        manifest["mask_checks"] = trainer.mask_checks
        manifest["groups"] = rollout.groups
        adapter_dir = args.output / "adapter"
        model.save_pretrained(adapter_dir, safe_serialization=True)
        manifest["adapter_sha256"] = hashlib.sha256(
            (adapter_dir / "adapter_model.safetensors").read_bytes()
        ).hexdigest()
        # Reload into the same frozen base, avoiding a second 3 GB GPU model.
        base = model.unload()
        reloaded = PeftModel.from_pretrained(base, adapter_dir, is_trainable=False)
        reloaded_state = get_peft_model_state_dict(reloaded)
        manifest["adapter_reload_exact"] = all(
            torch.equal(value, reloaded_state[key].detach().cpu()) for key, value in after.items()
        )
        passed = (
            manifest["actual_steps"] == args.steps
            and math.isfinite(manifest["train_loss"])
            and manifest["frozen_base_before"] == manifest["frozen_base_after"]
            and manifest["adapter_reload_exact"]
            and rollout.reward_calls == len(rollout.episodes)
            and manifest["successful_tool_calls"] > 0
            and sum(m["environment_tokens_excluded"] for m in trainer.mask_checks) > 0
        )
        manifest["nonzero_gradient_steps"] = sum(v > 0 for v in callback.gradient_norms)
        manifest["status"] = "passed" if passed else "failed_evidence_gate"
        write_json(args.output / "adapter_changes.json", deltas)
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        (args.output / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        traceback.print_exc()
    finally:
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["elapsed_seconds"] = time.perf_counter() - started
        write_json(args.output / "run_manifest.json", manifest)
    print(
        json.dumps(
            {
                k: v
                for k, v in manifest.items()
                if k
                in (
                    "status",
                    "error",
                    "actual_steps",
                    "train_loss",
                    "adapter_tensors_changed",
                    "max_adapter_abs_change",
                    "adapter_reload_exact",
                    "peak_allocated_mib",
                    "rollouts",
                    "successful_tool_calls",
                    "elapsed_seconds",
                )
            },
            indent=2,
        ),
        flush=True,
    )
    return 0 if manifest["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
