# Pre-analysis plan (DRAFT, NOT PREREGISTERED)

Historical draft for the larger proposed study. The executed compute-reduced release uses
[local-pilot-plan.md](local-pilot-plan.md) and the immutable
[local-pilot-v1 freeze](../configs/local-pilot-v1.json). Statements below describe the
original planning stage; this document is not the executed pilot's preregistration.

Version 0.1. No formal model results have been observed. This document must be frozen with
the eventual training schedule, data manifest and source commit before formal experiments.

## Population and estimands

Synthetic tasks stratified by family, difficulty and split. Planned evaluation includes full
ID/OOD/adversarial sets at K=2 and K=8, with a frozen stratified subset at K=0,1,2,4,8.
Every model/budget combination generates a fresh trajectory. Main decoding is greedy.

Primary contrasts are paired R2-R1 Accuracy@2 and mean D/task at K=8, by split and matched
training seed. The proposed duplicate primary endpoint uses K=8.
This evaluation budget is part of the specification to freeze before runs.
Secondary contrasts: R3-R1 and R4-R3 accuracy, N/task and D/task at K=2 and K=8.
Report percent-point accuracy differences and absolute call-count differences.

## Denominators and uncertainty

All observed failed/empty/malformed/denied episodes count in the accuracy denominator.
Infrastructure failures before execution are missing, not observed errors; preserve their
status and retry under the same frozen config. Detect duplicate task/seed/budget rows.
Report task coverage and missingness before comparing conditions.

Report each of three paired seeds, their mean and range. With one seed, label results pilot.
Within a fixed run, paired cluster bootstrap (2000 replicates; proposed RNG seed 314159)
resamples template clusters within split, retaining both conditions' task pairing. The small
number of templates is a substantial uncertainty limitation; report cluster counts and an
explicitly exploratory task bootstrap sensitivity. If worlds later span multiple tasks,
revise the clustering rule before freezing. Task uncertainty is not training-seed uncertainty.
No confirmatory significance testing is planned; do not select results by p values.

## Common metrics

C/task; N/task; D/task; sum(D)/sum(N); valid requests/N; successful requests/N;
N=K fraction among K>0; denied attempts; parse errors; generated tokens; cumulative input
tokens across generation calls; peak context tokens; end-to-end runtime measured on matched
hardware/batch/cache settings. Empty denominators are null/NA. Runtime is not deterministic.

R2 training reward is interpreted within R2 only. Offline common rescoring of the same
trajectories is permitted; different rewards' raw magnitudes are not comparable capability.
Same rollout counts do not imply equal training compute; report tokens and GPU hours.

## Proposed figures and failure sampling

Generate six figures only from real model logs: training/validation trajectories;
accuracy-budget curves; family-specific calls/duplicates; split comparisons;
accuracy/call Pareto plot; U(lambda)=E[C]-lambda*E[N] for lambda=0,.01,.03,.05,.10.
Lambda is a normalized scenario, not a dollar valuation.
Use seeded stratified sampling of at most five traces per failure category/condition/split
and disclose unavailable categories. Link traces and run hashes.

## Decisions still to freeze

GPU/software/model revision, actual common starting checkpoint, training task order,
optimizer schedule, final safety/token/context limits, richer OOD scope if feasible,
evaluation subset IDs, baseline thresholds measured on available validation tasks, and
actual compute-based downgrade from 3 seeds if required. Pilot validation has 64 tasks;
the baseline uses this validation bank, with held-out test tasks reserved for evaluation.
