# Synthetic task data

Generate development data with `uv run python -m tooluse.generate_data`.
The pilot counts are train=128, validation=64, test_id=100, test_ood=100, adversarial=40.
The formal-sized generator supports 4000/400/500/500/200, but no formal test release is frozen.

Families A-E cover direct comparison, lookup, optional calculation, two-lookup multiplication
and distractors. OOD is a held-out wording-template split. Adversarial tasks add a verification
nudge; they are not a comprehensive adversarial benchmark. Difficulty strata vary integer
range and fractional rates, with matched counts for ID and OOD.

Each task has a disjoint hashed world/entity namespace, its own deterministic generation
stream by split, and a stored oracle answer. Numeric-only near-duplicates are filtered by
base family and sorted numeric operands across all splits, including OOD paraphrases.
Because duplicate rejection compares earlier splits, later banks can change if earlier
split sizes change. The profile, seed, generator source hash and file hashes identify a bank.

The public model-input boundary is an allowlist. Dataset rows contain private world, answer
and oracle fields: never serialize whole rows into model prompts. Values explicitly given
in direct/compute questions are intentional inputs, not answer leakage.

Accuracy uses exact Decimal equality (tolerance=0); current templates avoid rounding ambiguity.
Calculator division returns a decimal expansion at precision 64. New division-answer templates
must specify answer rounding/tolerance before dataset freezing.

Before formal evaluation: review template diversity, freeze generator/configuration, generate
a new bank and hash manifest, lock the analysis plan, and do not tune on test answers.
Development test fixtures and oracle checks are not model test-set performance.
