# What changes when eight answers share a reward group?

Only four of ten prompts in my [fixed-policy probe](../reports/diagnostic-case-study/sampling-results.md)
ever produced both a correct and an incorrect answer within the same eight draws.
One prompt did so for all three seeds. That made me wonder how much of the
apparent advantage of a larger group came from simply paying for more answers.

## Reusing the same 240 answers

The old comparison took the first 2, 4 or 8 answers to each prompt for each seed.
That found both outcomes in 3, 5 and 8 of the 30 blocks. A longer prefix always
keeps any variation already found in the shorter one.

This time I kept all eight answers per block and varied only how they were
grouped. For example, if seven answers are right and one is wrong, every way
of splitting those answers into four pairs gives exactly one mixed pair. A single
group of eight also gives one mixed group, but now all eight answers belong to it.

| Group size | Total groups | Expected mixed groups | Mixed groups per 1,000 generated tokens | Share of generated tokens in mixed groups |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 120 | 10.57 | 1.042 | 15.41% |
| 4 | 60 | 10.00 | 0.985 | 29.26% |
| 8 | 30 | 8.00 | 0.788 | 45.84% |

Each row uses the same 192 correct answers, 48 wrong answers and 10,150
generated tokens. The last three columns are expectations over uniform
partitions within each prompt and seed. For group size $G$, each subset of
$G$ answers appears with probability $(8/G)/\binom{8}{G}$. I enumerate each
subset that contains both outcomes and add that probability to the expected
count. Multiplying by its generated token count before summing gives expected
token coverage. R1 is binary correctness.

In this sample, larger groups covered more tokens even as the expected number
of mixed groups fell. Token coverage doesn't tell us the gradient magnitude, how many
optimizer steps would be useful, or whether a trained model would improve.

## Check the numbers

From the repository root, run `python research/replay_fixed_budget.py` with
Python 3.11 to 3.13. The [script](replay_fixed_budget.py) uses the standard
library and this repository's tool environment. It checks the input hashes,
replays the events and scores for all [248 trajectories](../experiments/sampling-probe-v1/rollouts.jsonl),
checks token accounting, excludes the eight token-identical repeat controls
and compares the result with [fixed-budget.json](fixed-budget.json).
To use a separate [source checkout](https://github.com/charliehuo6-blip/llm-tool-use-evaluation/tree/d1f8db48ed6e38b09093321f79f81b37390a590b),
append `--repo PATH`. No model weights or GPU are needed for this replay.

## Next experiment, still unrun

Will higher temperature create more mixed groups, and how often will that come
at the cost of a correct answer? Both [G=2](../configs/local-pilot-v1.json)
and [G=8](../configs/local-g8-v2.json) pilots used temperature 1.0.
I chose 0.7 as a new comparison.

I fixed the following design before new sampling. The hashes below identify
local files. This note doesn't distribute the SFT adapter or the GPU runner.
The public replay above only covers the earlier experiment.

* Use the same Qwen2.5-1.5B-Instruct model and SFT adapter identified in the
  [original protocol](../configs/sampling-probe-v1.json). Freeze all parameters.
  Allow up to 512 generated tokens and eight tool calls per answer.
* Exclude the 29 distinct training prompts used by the two pilots and the old
  probe. Select two prompts per family and difficulty combination, 20 in all.
  These prompts may have been seen during SFT. They cannot measure generalization.
* For each prompt and seed (12003, 45007, 81013), sample eight answers at each
  temperature. Reset the random stream for every slot and match it across
  temperatures. Alternate which temperature runs first. Four jobs each collect
  240 study draws and eight repeat controls. Two smoke draws use a separate prompt.
* For each prompt, subtract the fraction of mixed blocks at 0.7 from the
  fraction at 1.0 across its three seeds. Average those 20 paired differences.
  Resample whole prompts within each family and difficulty combination 10,000
  times (seed 941). With just two prompts per stratum, treat the percentile
  interval as descriptive. Report correctness, termination reasons, generated
  tokens and the regrouping table alongside it.
* Require all four jobs, matching model and environment fingerprints, unchanged
  parameters, successful event replay and identical repeat tokens and masks.
  Keep failed attempts and investigate discrepancies before pooling.

The table gives the numeric suffixes of the training IDs, in family order.
The two smoke draws use train-00083.

| Job | A | B | C | D | E |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 120 | 126 | 112 | 48 | 74 |
| 1 | 115 | 31 | 37 | 3 | 79 |
| 2 | 110 | 56 | 82 | 38 | 44 |
| 3 | 95 | 41 | 117 | 43 | 29 |

| Local file | SHA-256 |
| --- | --- |
| protocol.json | `bcd9a9e620651b01f34abd20c2f5e7347562b296de8d661c2fe8f0c8dcea580e` |
| probe.py | `37e896863e3e5863d1929ebfd7b865d9312ec0ebb29c3f0be62eb42f7d036ccd` |
| plan.json | `0af3c7827d3f1825f5e3edcc9c0cd2fc26e846916505517da727a04bfb1ef14d` |
