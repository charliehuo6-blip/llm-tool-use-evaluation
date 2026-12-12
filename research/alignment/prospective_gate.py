"""CPU transport check with actual TRL helpers. No model or training loop is loaded."""

import argparse
import json
import os
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from audit_alignment import (
    COHORTS,
    COMMIT,
    HERE,
    checked_bytes,
    match_mask,
    read_tokenizer,
    reconstruct,
    require,
)


class PositionGate:
    """One group, one pass. Supply prompt IDs from the rollout, independently of the loss input."""

    def __init__(self, rows, prompts, tok):
        self.expected = {}
        self.unseen = Counter()
        for row, prompt in zip(rows, prompts, strict=True):
            key = tuple(prompt), tuple(row["completion_ids"])
            reference, _, _ = reconstruct(row, tok)
            require(
                self.expected.setdefault(key, reference) == reference,
                "ambiguous exact duplicate",
            )
            self.unseen[key] += 1
        require(bool(self.expected), "empty reference group")

    def observe(self, inputs):
        fields = (
            "prompt_ids",
            "prompt_mask",
            "completion_ids",
            "completion_mask",
            "tool_mask",
        )
        tensors = [inputs[k] for k in fields]
        require(all(t.ndim == 2 for t in tensors), "expected batch matrices")
        require(
            tensors[0].shape == tensors[1].shape
            and tensors[2].shape == tensors[3].shape == tensors[4].shape,
            "tensor shape mismatch",
        )
        for prompt, live, ids, valid, policy in zip(*(v.tolist() for v in tensors), strict=True):
            require(
                all(type(v) is int and v in (0, 1) for v in live + valid + policy),
                "mask type",
            )
            m, n = sum(live), sum(valid)
            require(
                0 < m <= len(live) and live == [0] * (len(live) - m) + [1] * m,
                "prompt padding",
            )
            require(
                0 < n <= len(valid) and valid == [1] * n + [0] * (len(valid) - n),
                "completion padding",
            )
            key = tuple(prompt[-m:]), tuple(ids[:n])
            require(self.unseen[key] > 0, "unknown or over-repeated trajectory")
            effective = [v * p for v, p in zip(valid, policy, strict=True)]
            match_mask(effective, self.expected[key] + [0] * (len(ids) - n))
            self.unseen[key] -= 1

    def finish(self):
        require(sum(self.unseen.values()) == 0, "unseen trajectories")


def run(repo, tok):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    require(version("trl") == "1.19.0", "requires TRL 1.19.0")
    import torch
    from trl.trainer.utils import pad, shuffle_sequence_dict, split_tensor_dict

    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(123)
    pins = json.loads((HERE / "inputs.json").read_bytes())
    counts = Counter()

    def padded(rows, value, side="right"):
        return pad(
            [torch.tensor(row, device="cpu") for row in rows],
            padding_value=value,
            padding_side=side,
        )

    for cohort, g in COHORTS.items():
        for condition in ("R1", "R2", "R3", "R4"):
            path = f"experiments/{cohort}/train-{condition}/rollouts.jsonl"
            records = [json.loads(b) for b in checked_bytes(repo, path, pins).splitlines()]
            for start in range(0, len(records), g):
                rows = records[start : start + g]
                # Prompt surrogates exercise matching, without claiming to recover prompt tokens.
                prompts = [list(r["summary"]["task_id"].encode()) for r in rows]
                ids = [r["completion_ids"] for r in rows]
                data = {
                    "prompt_ids": padded(prompts, 0, "left"),
                    "prompt_mask": padded([[1] * len(p) for p in prompts], 0, "left"),
                    "completion_ids": padded(ids, 151643),
                    "completion_mask": padded([[1] * len(r) for r in ids], 0),
                    "tool_mask": padded([r["policy_loss_mask"] for r in rows], 1),
                    "index": torch.arange(g, device="cpu"),
                }
                batch = shuffle_sequence_dict(data)
                parts = split_tensor_dict(batch, g)
                gate = PositionGate(rows, prompts, tok)
                counts["groups"] += 1
                counts["reordered_groups"] += int(batch["index"].tolist() != list(range(g)))
                for part in parts:
                    n = int(part["completion_mask"].sum())
                    counts["padding_positions"] += int(part["completion_mask"].numel()) - n
                    counts["valid_positions"] += n
                    counts["microbatches"] += 1
                    mask = part["tool_mask"][0, :n].tolist()
                    if 0 in mask:
                        edge = mask.index(0)
                        corrupted = part["tool_mask"].clone()
                        corrupted[0, edge - 1], corrupted[0, edge] = 0, 1
                        require(corrupted.sum() == part["tool_mask"].sum(), "control totals")
                        try:
                            gate.observe({**part, "tool_mask": corrupted})
                        except ValueError as exc:
                            require(
                                str(exc).startswith(f"mask position {edge - 1}:"),
                                "unexpected rejection",
                            )
                            counts["same_count_rejections"] += 1
                        else:
                            raise ValueError("missed swapped labels")
                    gate.observe(part)
                gate.finish()
    require(
        counts["groups"] == 160
        and counts["microbatches"] == 800
        and counts["same_count_rejections"] == 440,
        "incomplete test",
    )
    require(
        counts["reordered_groups"] > 0 and counts["padding_positions"] > 0,
        "no permutation or padding",
    )
    return {
        "source": COMMIT,
        "trl": version("trl"),
        "torch": version("torch").split("+")[0],
        "seed": 123,
        "results": dict(counts),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.repo, read_tokenizer(args.tokenizer)), indent=2, sort_keys=True))
