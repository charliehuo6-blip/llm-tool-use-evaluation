# References and verification

Official abstract/metadata pages checked on 2026-11-27. These are methodological context,
not claims that this project reproduces their benchmarks or reported improvements.

- Shao et al., [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300).
  Introduces GRPO. This project uses TRL's implementation rather than reimplementing the loss.
- Qian et al., [ToolRL: Reward is All Tool Learning Needs](https://arxiv.org/abs/2504.13958).
  Studies reward design for tool learning. Our synthetic four-reward pilot is a separate experiment.
- Liu et al., [On Effectiveness and Efficiency of Agentic Tool-calling and RL Training](https://arxiv.org/abs/2606.00135).
  Motivates explicit evaluation protocols and reporting prompts that produce no learning signal.
- Sun et al., [LLM Agents Already Know When to Call Tools -- Even Without Reasoning](https://arxiv.org/abs/2605.09252).
  Context for distinguishing tool necessity from indiscriminate call suppression; not reproduced here.
- Ye et al., [CARE-PO: Controllable Tool-Call Efficiency for LLM Agents](https://arxiv.org/abs/2611.12125).
  Context for capability/call-cost trade-offs. We do not implement CARE-PO or claim its results.

Implementation sources:

- [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), Apache-2.0.
  Executed revision: `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. Full file fingerprints
  accompany local runs; base weights are not redistributed.
- [TRL GRPO documentation](https://huggingface.co/docs/trl/grpo_trainer).
  Installed TRL 1.19.0 source was inspected for repeated prompt sampling, custom rollouts,
  environment-token masks and frozen reference adapter initialization. Real GPU runs exercise these paths.
- [PEFT LoRA API](https://huggingface.co/docs/peft/package_reference/lora).
  Installed PEFT 0.22.0 was used; saved adapters were reloaded and checked exactly.

The arXiv records establish paper identity and abstract-level context. We do not infer
verified proceedings publication from an arXiv comments field or claim a full reproduction review.
