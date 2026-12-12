# Historical GRPO token alignment

All 70,595 unpadded completion positions in the eight archived training runs matched the spans reconstructed from the token stream and tool events. Of these, 38,803 were sampled tokens and 31,792 were environment feedback. There were 1,617 turns, including 817 events (767 successful, 10 failed, 5 invalid, 35 parse errors). A total of 440 trajectories contained feedback. The other 360 had no policy-to-feedback boundary to test.

This is a consistency check within a recorded experiment. It does not establish the provenance of every historical model output or recover the exact loss tensors seen by the optimizer.

## Reproduction

For a [manual Linux CPU run](../../.github/workflows/grpo-replay.yml), open Actions, select **GRPO CPU reproduction** and run it on main. The job uses the archived records, downloads just the public Qwen tokenizer from the model repository and verifies its SHA-256. It also checks the [fixed-budget calculation](../temperature-study.md) and the [loss derivatives](../trl-loss-mask.md). The derivative check uses a tiny randomly initialized model. No pretrained weights or GPU are needed.

The archive inputs are pinned to the [study snapshot](https://github.com/charliehuo6-blip/llm-tool-use-evaluation/tree/d1f8db48ed6e38b09093321f79f81b37390a590b) and the [tokenizer.json at the pinned model revision](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/tokenizer.json). Preserve file bytes, including line endings. The script uses only the sixteen pinned JSON and JSONL files in `inputs.json` and the tokenizer. It checks Git blob IDs and the tokenizer's SHA-256. No model weights or network access are required.

Use a checkout that includes this directory and the archived experiments. The original snapshot identifies the input data and predates these scripts. Use Python 3.11 or newer with `tokenizers==0.23.3`. The measured environment used Python 3.13.2.

From the repository root, enter `research/alignment` once. Use the same working directory for the optional replay. Replace the tokenizer path in each Python command with your local file or its direct parent directory. The argument `--repo ../..` points back to the repository root.

```sh
cd research/alignment
python audit_alignment.py --repo ../.. --tokenizer /path/to/tokenizer.json --check results.json
python check_controls.py --repo ../.. --tokenizer /path/to/tokenizer.json
```

Omit `--check results.json` to print the full new report. The tests make corrupted copies in memory. The source files are never edited.

## Coverage

All eight runs have 20 sampled prompt groups each. Eleven groups per run contain feedback. The 160 group instances reuse prompts across runs, so they cannot be treated as 160 independent questions.

| Group size | Run | Trajectories | With feedback | Turns | Policy tokens | Feedback tokens | Order differences |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2 | R1 | 40 | 22 | 80 | 1,921 | 1,560 | 0 |
| 2 | R2 | 40 | 22 | 80 | 1,921 | 1,560 | 0 |
| 2 | R3 | 40 | 22 | 80 | 1,921 | 1,560 | 0 |
| 2 | R4 | 40 | 22 | 80 | 1,921 | 1,560 | 0 |
| 8 | R1 | 160 | 88 | 326 | 7,910 | 6,463 | 16 |
| 8 | R2 | 160 | 88 | 324 | 7,748 | 6,371 | 19 |
| 8 | R3 | 160 | 88 | 326 | 7,748 | 6,447 | 24 |
| 8 | R4 | 160 | 88 | 321 | 7,713 | 6,271 | 14 |
| | **Total** | **800** | **440** | **1,617** | **38,803** | **31,792** | **73** |

## What could have gone wrong

- **A wrong boundary with correct totals.** The scanner looks for a sampled EOS within 96 positions. When none occurs it takes the full cap, checks decoded text and expects any closing EOS in the following wrapper to be supplied by the environment. It independently renders each tool response from recorded events and matches the entire encoded suffix. Only after constructing spans does it inspect saved turn lengths, token totals and mask labels. The code uses no trainer or study imports. Unsupported branches fail closed.
- **A false error from re-encoding model text.** In G=8 R1 episode 70, zero-based turn 2 reached the 96-token cap. The original IDs decode to the saved text. Re-encoding that text produces different IDs. The inserted closing EOS at offset 243 belongs to feedback. The audit uses decode equality for model text and exact ID equality for deterministic feedback. It reports this one noncanonical turn.
- **A false error from order.** Directly comparing the trainer's paired policy and feedback counts to rollout rows by index gives 73 differences across 28 groups. TRL 1.19.0 calls `shuffle_sequence_dict` before splitting the generation batch. Each group's multiset of paired counts matches. Historical loss records have counts without trajectory IDs, so the exact permutation and token-level use at loss time remain unknown.
- **A check that never fails.** For each transition between model and feedback, the script swaps the two neighboring labels in isolation. All 1,634 injected errors preserve counts, and the same comparator used on the originals rejects every swap at its first changed index. Twelve tests also cover changed token IDs, event text, lengths, identities, malformed masks, and count permutations.

The reconstruction trusts the recorded events and generation protocol. It does not recompute world facts or detect coordinated tampering of all logs. This audit covers text-only runs with a 512-token model budget, eight tool calls available, ordinary 96-token turns and a final answer. Unsupported interaction types, branch changes and different cohorts require explicit review.

## Optional prospective gate

Run this command from the same `research/alignment` directory.

```sh
python prospective_gate.py --repo ../.. --tokenizer /path/to/tokenizer.json
```

This separate CPU replay uses the study's ML environment with TRL 1.19.0 and PyTorch 2.11.0. It applies the installed TRL functions `pad`, `shuffle_sequence_dict` and `split_tensor_dict` to archived IDs and labels. Prompt surrogates are the bytes of the task ID. The run uses seed 123 with a fresh permutation. It does not invoke a model, the original trainer, generation or backward propagation.

All 800 microbatches passed with 70,595 valid positions and 9,141 padded positions. The replay reordered 115 groups out of 160. The first model-to-feedback swap in every eligible trajectory was rejected before checking the original microbatch, for 440/440 rejections. These controls overlap the 1,634 transition tests. See [replay results](gate-results.json).

For a future single-process, one-pass run, create a fresh `PositionGate(rows, prompts, tokenizer)` per group after rollout. Supply the original unpadded prompt token ID lists, full trajectory rows and the pinned low-level tokenizer. Before each loss call, pass its input dictionary to `gate.observe(inputs)`. It locates rows by the pair of unpadded prompt and completion IDs, accounts for duplicates, and verifies the entire effective mask including padding. After the last microbatch and before the optimizer step, call `gate.finish()` to reject missing rows. On any failure, stop the run and discard the accumulated gradients. This live integration has not been enabled. It assumes a single process, a single pass, left-padded prompts, right-padded completions and the same rollout branches. A new protocol or distributed sampler requires a separate check.
