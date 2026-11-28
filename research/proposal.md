# Proposal: reward design and budget-constrained tool use

Status: planned empirical study; CPU engineering started 2026-11-27.

This is the original larger-study roadmap. The v0.1.0 release is scoped to the
[local single-seed pilot](local-pilot-plan.md), with its own frozen configuration.

Investigate whether a successful-tool-call bonus leads a small language model to repeat
successful calls and whether cost penalties improve the accuracy/call trade-off. This is a
deliberately distorted incentive experiment, not a claim about universal agent behavior.

H1: R2 increases duplicate successful calls relative to R1.
H2: within-condition reward improvement can decouple from independent accuracy.
H3: evaluation at generous budgets can conceal differences at K=2.
H4: R3 versus R1 and R4 versus R3 can reduce costs, potentially sacrificing accuracy.

Use Qwen2.5-1.5B-Instruct with LoRA and actual GRPO, four rewards and ideally three matched
seeds (42, 123, 2027). All conditions share the starting checkpoint, task schedule and rollout
opportunities. An optional common SFT warm-up uses train-only oracle traces. Preserve the
original base and SFT baselines. The design uses local model inference.

The CPU environment uses immutable synthetic lookup records and bounded arithmetic, without
internet tools or private data. Each individual request consumes one slot, including invalid
and execution-failed calls. A final-only opportunity is reserved within uniform token limits.

Success is a trustworthy result, including null effects or training failure. Milestones:
CPU infrastructure; verified model integration; actual smoke and pilot; frozen formal schedule;
matched reward-condition runs; independent evaluation; analysis and reporting.
CPU validation covers the environment; native-model integration requires a successful GPU smoke run.
