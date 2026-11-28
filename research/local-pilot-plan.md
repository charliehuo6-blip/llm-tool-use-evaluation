# Frozen local-pilot protocol (before test inference)

This release targets a complete local single-seed pilot, not the larger proposed study.
Development used only train/validation. Historical failed and weaker attempts remain saved.
The executable freeze will be `configs/local-pilot-v1.json`, created after development
validation and before reward-condition training or any test inference.

- Shared initialization: the second development SFT (rank 8, six epochs, LR 2e-4,
  128 unique train tasks). Confirm multi-query readiness on validation before freezing.
- Conditions: R1, R2, R3, R4, same initial adapter and copied frozen KL reference.
- Seed 42, 20 GRPO optimizer steps, G=2, 40 sampled completions per condition,
  batch 1 / accumulation 2, LR 1e-5, beta .04, temperature 1, no reward retuning.
- Each environment has K=8, a 512 sampled-token cap, eight regular turns and a reserved
  final-only opportunity. Training context 1536, evaluation context 2048; per-turn cap 96.
- Fresh greedy evaluation for raw M0, shared M0-SFT and all four trained adapters.
  BF16 merged-adapter inference, batch up to four, same engine for all six conditions.
- Stratified test cohorts fixed by seed 314159: ID 20, wording-OOD 20, adversarial 10.
  ID gets K=0,1,2,4,8; the other cohorts get K=2,8. Total 960 independent episodes.
  These are subsets, not full test-bank estimates. No borrowing test samples for training.
- Primary exploratory contrasts: R2-R1 accuracy at K=2 and duplicates/task at K=8.
  Secondary R3-R1 and R4-R3. Paired template-cluster bootstrap, 2000 replicates,
  bootstrap seed 314159. Few clusters and one model seed limit interpretation.
- All observed failures count; infrastructure-missing cases are explicit and prevent
  complete paired analysis. Audit every tool event and all reward/group/mask accounting.
- Zero-gradient or unchanged-weight outcomes are valid observations, not silently retried.
  A failed infrastructure/evidence gate is preserved. Any feasibility change before test
  inference creates a new freeze and restarts all affected conditions under matching settings.
- Report six real-data figures, common accuracy/resource metrics, sampled failures, and
  actual compute. Different reward scales are not comparable capability measures.

No formal preregistration claim is made. The public release will include this protocol,
source fingerprints and the exact cohorts so that the local result can be inspected.
