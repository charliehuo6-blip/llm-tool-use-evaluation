"""Offline CPU regression test for the pilot's TRL loss path. No optimizer steps."""

import hashlib
import json
import math
import os
import platform
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
from trl import GRPOConfig

from tooluse import train


def rollout(prompts, trainer):
    # Fixed model / feedback / model spans. Both rows end in EOS (2).
    return {
        "prompt_ids": [[1, 3], [1, 3]],
        "completion_ids": [[4, 5, 6, 7, 2], [9, 8, 2]],
        "env_mask": [[1, 0, 0, 1, 1], [1, 0, 1]],
        "logprobs": None,
    }


def reward(completions, **kwargs):
    return [1.0, 0.0]


def make_trainer(directory):
    vocab = {f"w{i}": i for i in range(16)}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="w15")),
        pad_token="w0",
        bos_token="w1",
        eos_token="w2",
        unk_token="w15",
    )
    torch.manual_seed(42)
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=16,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=32,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            attn_implementation="eager",
        )
    )
    adapter = LoraConfig(r=2, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    args = GRPOConfig(
        output_dir=directory,
        per_device_train_batch_size=2,
        num_generations=2,
        max_completion_length=8,
        beta=0.04,
        temperature=1.0,
        loss_type="grpo",
        use_cpu=True,
        bf16=False,
        fp16=False,
        report_to="none",
        save_strategy="no",
        disable_tqdm=True,
        activation_checkpointing=False,
        dataloader_pin_memory=False,
    )
    trainer = train.MaskAuditedTrainer(
        model=get_peft_model(model, adapter),
        args=args,
        train_dataset=Dataset.from_list([{"prompt": "w3"}]),
        processing_class=tokenizer,
        reward_funcs=reward,
        rollout_func=rollout,
    )
    # Normally set by the training loop. No training loop runs in this test.
    trainer.current_gradient_accumulation_steps = 1
    trainer.model.train()
    return trainer


def measure(trainer, batch):
    # Observe the fused LM head output *before* TRL applies any loss mask.
    scores = []
    handle = trainer.model.register_forward_hook(
        lambda model, args, output: scores.append(output.log_probs)
    )
    try:
        loss = trainer._compute_loss(trainer.model, batch)
    finally:
        handle.remove()
    (logps,) = scores
    (gradient,) = torch.autograd.grad(loss, logps)
    width = batch["completion_ids"].shape[1]
    assert not torch.count_nonzero(gradient[:, :-width])
    return loss.item(), gradient[:, -width:], logps.detach()[:, -width:]


def check_case(trainer, batch, active, reference, kl_only):
    loss, gradient, scores = measure(trainer, batch)
    torch.testing.assert_close(scores, reference)
    # At on-policy ratio 1, bias-corrected KL contributes beta * (logp - ref).
    # Check each position against the fixture, independently of TRL mask accounting.
    gap = scores - batch["ref_per_token_logps"]
    advantages = batch["advantages"][:, None]
    expected = (trainer.beta * gap - advantages) * active / (2 * active.sum(1, keepdim=True))
    torch.testing.assert_close(gradient, expected, atol=1e-7, rtol=1e-5)
    assert torch.count_nonzero(gradient[~active]) == 0
    if not kl_only:
        assert torch.count_nonzero(gradient[active]) == 5
    return {"loss": loss, "d_loss_d_completion_logp": gradient.tolist()}


def probe(trainer):
    batch = trainer._generate_and_score_completions([{"prompt": "w3"}, {"prompt": "w3"}])
    assert batch["completion_mask"].tolist() == [[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]]
    assert batch["tool_mask"].tolist() == [[1, 0, 0, 1, 1], [1, 0, 1, 1, 1]]
    assert batch["advantages"][0] > 0 > batch["advantages"][1]
    assert batch.get("old_per_token_logps") is None and trainer.args.use_bias_correction_kl
    reference = batch["ref_per_token_logps"]
    active = torch.tensor([[True, False, False, True, True], [True, False, True, False, False]])

    # Swap one feedback and one policy position. Counts stay identical, so the
    # wrapper's aggregate diagnostics alone cannot distinguish these inputs.
    wrong = batch["tool_mask"].clone()
    wrong[0, 1], wrong[0, 3] = 1, 0
    swapped = active.clone()
    swapped[0, 1], swapped[0, 3] = True, False

    # Remove the advantage term and perturb only one feedback and two padding scores.
    shifted = reference.clone()
    shifted[0, 1] -= 0.5
    shifted[1, 3:] -= 0.5
    kl = {"ref_per_token_logps": shifted, "advantages": torch.zeros_like(batch["advantages"])}
    cases = {}
    for name, mask, expected in (
        ("correct", batch["tool_mask"], active),
        ("swapped", wrong, swapped),
    ):
        data = {**batch, "tool_mask": mask}
        cases[name] = check_case(trainer, data, expected, reference, kl_only=False)
        cases[name + "_kl_only"] = check_case(
            trainer, {**data, **kl}, expected, reference, kl_only=True
        )

    assert trainer.mask_checks == [{"environment_tokens_excluded": 3, "policy_tokens": 5}] * 4
    assert abs(cases["correct_kl_only"]["loss"]) < 1e-7
    # One exposed position, three active tokens in its row, two rows in the batch.
    expected_loss = trainer.beta * (math.exp(-0.5) + 0.5 - 1) / 6
    assert math.isclose(cases["swapped_kl_only"]["loss"], expected_loss, abs_tol=1e-7)
    assert cases["correct"]["d_loss_d_completion_logp"][0][1] == 0
    assert cases["swapped"]["d_loss_d_completion_logp"][0][1] != 0

    missing = dict(batch)
    del missing["tool_mask"]
    for bad in (missing, {**batch, "tool_mask": wrong[:, :-1]}):
        try:
            trainer._compute_loss(trainer.model, bad)
        except RuntimeError as error:
            if str(error) != "tool loss mask missing or misaligned":
                raise
        else:
            raise AssertionError("Invalid mask passed the wrapper")

    packages = ("torch", "trl", "transformers", "peft", "accelerate", "datasets", "tokenizers")
    return {
        "status": "passed",
        "scope": "CPU loss probe with random tiny Qwen2, rank-2 LoRA and fixed rollouts",
        "python": platform.python_version(),
        "packages": {name: version(name) for name in packages},
        "train_py_sha256": hashlib.sha256(Path(train.__file__).read_bytes()).hexdigest(),
        "completion_mask": batch["completion_mask"].tolist(),
        "tool_mask": batch["tool_mask"].tolist(),
        "advantages": batch["advantages"].tolist(),
        "beta": trainer.beta,
        "rejected": ["missing_tool_mask", "wrong_shape"],
        "cases": cases,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    if version("trl") != "1.19.0":
        raise RuntimeError("This integration test targets TRL 1.19.0")
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as directory:
        print(json.dumps(probe(make_trainer(directory)), indent=2, allow_nan=False))
