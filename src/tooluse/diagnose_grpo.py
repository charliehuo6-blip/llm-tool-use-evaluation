"""Instrument the immutable v0.1 trainer for separate, train-only recovery experiments.

Only sampling temperature/beta are overridden from the new config. Group size,
seed and step count already come from that config in the original trainer.
No reward edits, rejection sampling, synthetic gradients, or test-task selection.
"""

import argparse
import hashlib
import json
from pathlib import Path

from tooluse import train


class DiagnosticTrainer(train.MaskAuditedTrainer):
    def _compute_loss(self, model, inputs):
        advantages = inputs["advantages"].detach().float().cpu().flatten().tolist()
        record = {"step": self.state.global_step, "advantages": advantages}
        path = Path(self.args.output_dir).parent / "actual_advantages.jsonl"
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        return super()._compute_loss(model, inputs)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args, _ = parser.parse_known_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    source = Path(__file__)
    if hashlib.sha256(source.read_bytes()).hexdigest() != config["diagnostic_source_sha256"]:
        raise ValueError("diagnostic source changed after experiment configuration")
    original_config = train.GRPOConfig
    original_trainer = train.MaskAuditedTrainer

    def configured_grpo(**kwargs):
        kwargs.update(
            temperature=config["training"]["temperature"], beta=config["training"]["beta"]
        )
        return original_config(**kwargs)

    train.GRPOConfig = configured_grpo
    train.MaskAuditedTrainer = DiagnosticTrainer
    try:
        status = train.main()
        if args.output.exists():
            train.write_json(args.output / "diagnostic_protocol.json", config)
        return status
    finally:
        train.GRPOConfig = original_config
        train.MaskAuditedTrainer = original_trainer


if __name__ == "__main__":
    raise SystemExit(main())
