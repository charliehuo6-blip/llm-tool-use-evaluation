"""Small shared SFT warm-up, gated by a complete audited baseline."""

import argparse
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer

from tooluse.audit import audit_bundle, canonical_json, task_digest
from tooluse.evaluate import readiness, write_json
from tooluse.prepare import read_bank
from tooluse.sft_data import supervised_example


def frozen_hash(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "data", "baseline", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")
    bank, _ = read_bank(args.data)
    bundle = json.loads((args.baseline / "bundle.json").read_text())
    audit = audit_bundle(bundle, bank["validation"])
    if not audit["complete"] or bundle["condition"] != "M0":
        raise ValueError("a complete raw-model baseline is required")
    if not readiness(bundle["episodes"])["sft_triggered"]:
        raise ValueError("predefined SFT gate was not triggered")
    with (args.checkpoint / "model.safetensors").open("rb") as stream:
        base_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if base_hash != bundle["initial_checkpoint_sha256"]:
        raise ValueError("baseline/base checkpoint mismatch")
    set_seed(42)
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    examples = [supervised_example(task, tokenizer) for task in bank["train"]]
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    before = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
    frozen_before = frozen_hash(model)
    args.output.mkdir(parents=True)
    config = SFTConfig(
        output_dir=str(args.output / "trainer"),
        num_train_epochs=6,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch",
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        seed=42,
        data_seed=42,
        max_length=2048,
        packing=False,
        dataset_kwargs={"skip_prepare_dataset": True},
    )
    manifest = dict(
        status="running",
        started_utc=datetime.now(timezone.utc).isoformat(),
        kind="development_shared_sft",
        seed=42,
        unique_train_tasks=len(examples),
        epochs=6,
        example_exposures=6 * len(examples),
        base_sha256=base_hash,
        train_digest=task_digest(bank["train"]),
        tokenized_examples_sha256=hashlib.sha256(canonical_json(examples).encode()).hexdigest(),
        gate=readiness(bundle["episodes"]),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        maximum_sequence_length=max(len(e["input_ids"]) for e in examples),
        supervised_tokens=sum(sum(x != -100 for x in e["labels"]) for e in examples),
        masked_tokens=sum(sum(x == -100 for x in e["labels"]) for e in examples),
    )
    write_json(args.output / "manifest.json", manifest)
    write_json(args.output / "config.json", config.to_dict())
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=Dataset.from_list(examples),
        processing_class=tokenizer,
    )
    collated = trainer.data_collator([examples[0]])
    if collated["labels"][0].tolist() != examples[0]["labels"]:
        raise RuntimeError("SFT collator changed assistant-only labels")
    result = trainer.train()
    adapter = args.output / "adapter"
    model.save_pretrained(adapter)
    tokenizer.save_pretrained(adapter)
    after = get_peft_model_state_dict(model)
    changed = sum(not torch.equal(before[k], v.detach().cpu()) for k, v in after.items())
    if not changed:
        raise RuntimeError("SFT did not update adapter weights")
    frozen_after = frozen_hash(model)
    gradients = [row["grad_norm"] for row in trainer.state.log_history if "grad_norm" in row]
    if (
        frozen_before != frozen_after
        or not gradients
        or not all(math.isfinite(g) and g > 0 for g in gradients)
    ):
        raise RuntimeError("frozen-weight or gradient evidence failed")
    expected = {k: v.detach().cpu().clone() for k, v in after.items()}
    reloaded = PeftModel.from_pretrained(model.unload(), adapter, local_files_only=True)
    if not all(
        torch.equal(expected[k], v.detach().cpu())
        for k, v in get_peft_model_state_dict(reloaded).items()
    ):
        raise RuntimeError("saved adapter reload differs")
    manifest.update(
        status="completed",
        finished_utc=datetime.now(timezone.utc).isoformat(),
        optimizer_steps=trainer.state.global_step,
        changed_adapter_tensors=changed,
        metrics=result.metrics,
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 1024**2,
        frozen_before=frozen_before,
        frozen_after=frozen_after,
        adapter_reload_exact=True,
        collator_labels_verified=True,
    )
    write_json(args.output / "training_logs.json", trainer.state.log_history)
    write_json(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
