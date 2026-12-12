# A loss mask can have the right count and the wrong positions

A control swaps a feedback token with a model token in a two-row batch. The trainer
reported five policy tokens and three excluded feedback tokens in both runs.
Even the scalar GRPO loss stayed the same. The gradient moved.

[Run the regression test](../scripts/check_trl_loss_mask.py) ·
[Recorded derivatives and package versions](../reports/diagnostic-case-study/trl-loss-mask.json)

## What changed

The first completion has five positions. The second ends early, giving a separate
check on two padding positions. Each number below is the derivative of the loss
with respect to one completion log probability in the first row.

| Position | Model | Feedback | Feedback | Model | EOS |
|---|---:|---:|---:|---:|---:|
| Correct mask | −0.117834 | 0 | 0 | −0.117834 | −0.117834 |
| Swapped mask | −0.117834 | −0.117834 | 0 | 0 | −0.117834 |

With correct labels, all five model positions across the batch had nonzero
derivatives. All three feedback positions and both padding positions had exactly
zero. Swapping positions 2 and 4 after batch preparation exposed one feedback
position and suppressed one genuine model position. Both masks passed the
[wrapper's shape check](../src/tooluse/train.py). The wrapper rejected
a missing mask and a mask with the wrong width.

To isolate the KL term, the test zeroes the advantages and lowers the reference log
probabilities by 0.5 at position 2 and both padding positions. With the correct
mask the loss and every derivative were zero. After the swap the loss was
0.0007102 and the exposed position had derivative 0.0033333. Padding stayed
excluded.

## Where the measurement starts and ends

The script instantiates the repository's `MaskAuditedTrainer` with a randomly
initialized, one-layer Qwen2 and rank-2 LoRA on CPU. A fixed rollout supplies
two synthetic completions and their `env_mask` values. TRL 1.19.0 handles
conversion to `tool_mask`, padding, group advantages, reference scoring and
the GRPO loss. A forward hook observes the fused head's log probabilities.
`torch.autograd.grad` measures their direct contributions to the loss.

At an on-policy ratio of one with bias-corrected KL, each active derivative
is `(beta * (logp - ref_logp) - advantage) / (2 * active_tokens_in_row)`.
The test checks this value at each position using separately specified expected
positions. Opposite advantages can cancel in the batch loss while individual
derivatives remain nonzero.

Feedback still supplies context for later predictions. This probe makes no
claim about gradients through that context or about whether historical rollouts
assigned the right token labels. It uses fixed token IDs, performs no optimizer
step and loads no pretrained weights.

## Reproduce

Use an environment with the [pilot dependencies](reproduction.md) and the
versions in the [record](../reports/diagnostic-case-study/trl-loss-mask.json).
The repository's default CPU-only verification environment omits the ML stack.
From the repository root run

```sh
python scripts/check_trl_loss_mask.py
```

The script runs on CPU with model downloads disabled and prints JSON.
A failed check exits with an error. The recorded Windows run used Python 3.13.2
and the frozen [training source](../src/tooluse/train.py) at commit
`cf6685655a054743f75a08f78b17fa8431040cee`. The test uses private TRL methods
and checks the TRL version before running.
