import copy
import json
from collections import Counter

import pytest

from tooluse.generate_data import make_bank, write_bank
from tooluse.preflight import readiness
from tooluse.prepare import prepare, read_bank, stratified_ids


@pytest.fixture
def bank():
    tasks = make_bank()
    return {
        split: [t for t in tasks if t["split"] == split]
        for split in ("train", "validation", "test_id", "test_ood", "adversarial")
    }


def test_training_schedules_are_shared_reproducible_and_train_only(bank):
    result = prepare(bank, prompt_groups=100)
    assert result == prepare(bank, prompt_groups=100)
    assert result["status"] == "candidate_not_formally_frozen"
    train_ids = {t["task_id"] for t in bank["train"]}
    schedules = result["training_schedules"]
    assert schedules["42"]["schedule_sha256"] != schedules["123"]["schedule_sha256"]
    for schedule in schedules.values():
        assert schedule["shared_by_conditions"] == ["R1", "R2", "R3", "R4"]
        assert len(schedule["groups"]) == 100
        assert all(
            g["task_id"] in train_ids and g["num_generations"] == 4 for g in schedule["groups"]
        )


def test_schedule_balances_family_difficulty(bank):
    tasks = bank["train"]
    by_id = {t["task_id"]: t for t in tasks}
    ids = stratified_ids(tasks, 1000, 42, repeat=True)
    counts = Counter((by_id[i]["family_id"], by_id[i]["difficulty"]) for i in ids)
    assert set(counts.values()) == {100}


def test_cohort_selection_is_unique_and_order_independent(bank):
    tasks = bank["test_id"]
    ids = stratified_ids(tasks, 40, 123)
    assert len(set(ids)) == 40
    assert ids == stratified_ids(list(reversed(tasks)), 40, 123)
    assert len(stratified_ids(tasks, len(tasks), 123)) == len(tasks)
    with pytest.raises(ValueError):
        stratified_ids(tasks, len(tasks) + 1, 123)


def test_training_rejects_validation_rows(bank):
    bad = copy.deepcopy(bank)
    bad["train"].append(bank["validation"][0])
    with pytest.raises(ValueError, match="train tasks only"):
        prepare(bad)


def test_bank_checksums_and_path_allowlist(tmp_path):
    path = tmp_path / "bank"
    write_bank(path)
    bank, manifest = read_bank(path)
    assert len(bank["train"]) == 128
    (path / "train.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        read_bank(path)
    manifest["files"]["../other.jsonl"] = manifest["files"].pop("train.jsonl")
    (path / "dataset_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="five expected"):
        read_bank(path)


def test_preflight_missing_dependencies_never_means_ready():
    result = readiness({"packages": {}, "nvidia_smi": "NVIDIA GPU"})
    assert len(result["blockers"]) >= 4
    assert not result["ready_for_template_and_rollout_probes"]
    assert not result["ready_for_formal_training"]


def test_preflight_even_passing_stack_does_not_certify_training():
    fixture = {
        "packages": {
            "torch": "test-installed",
            "trl": "test-installed",
            "peft": "test-installed",
            "transformers": "5.2.0",
        },
        "import_probe": "completed_not_rollout_validated",
        "cuda_available": True,
        "environment_factory_parameter": True,
        "iteration_parameter": True,
    }
    result = readiness(fixture)
    assert result["ready_for_template_and_rollout_probes"]
    assert not result["ready_for_formal_training"]
    for version in ("4.57.0", "5.1.9", "5.2.0rc1", "invalid"):
        fixture["packages"]["transformers"] = version
        assert not readiness(fixture)["ready_for_template_and_rollout_probes"]
