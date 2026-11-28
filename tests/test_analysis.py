import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tooluse.audit import audit_bundle, task_digest
from tooluse.demo import oracle_episode
from tooluse.environment import Episode
from tooluse.generate_data import generate
from tooluse.statistics import compare, quantile, summarize_seeds


def fixture_bundle(tasks, condition="R1", repeats=0, budget=8, seed=42):
    """Intentionally scripted; hashes identify fixture labels, not model weights."""
    run_id = f"scripted-{condition}-{seed}"
    episodes = []
    for i, task in enumerate(tasks):
        env = oracle_episode(task, budget, repeats=repeats, run_id=run_id, episode_id=str(i))
        episodes.append({"summary": env.summary(), "events": env.events})
    return {
        "kind": "scripted_test_fixture",
        "condition": condition,
        "training_seed": seed,
        "evaluation_seed": 0,
        "budget": budget,
        "split": tasks[0]["split"],
        "run_id": run_id,
        "dataset_sha256": task_digest(tasks),
        "protocol_sha256": hashlib.sha256(b"scripted-test-protocol").hexdigest(),
        "initial_checkpoint_sha256": hashlib.sha256(b"no-model-fixture-base").hexdigest(),
        "checkpoint_sha256": hashlib.sha256(f"no-model-fixture-{condition}".encode()).hexdigest(),
        "episodes": episodes,
        "missing": [],
    }


@pytest.fixture
def tasks():
    return list(generate("test_id", 20))


def test_replay_accepts_real_environment_events(tasks):
    bundle = fixture_bundle(tasks, repeats=3)
    audit = audit_bundle(bundle, tasks)
    assert audit["complete"] and audit["observed"] == 20
    assert audit["kind"] == "scripted_test_fixture"


@pytest.mark.parametrize(
    "field,value",
    [
        ("charged_calls", 0),
        ("duplicate_calls", 4),
        ("correct", 0),
        ("budget", 1),
        ("correct", True),
    ],
)
def test_summary_tampering_is_rejected(tasks, field, value):
    bundle = fixture_bundle(tasks, repeats=2)
    bundle["episodes"][1]["summary"][field] = value
    with pytest.raises(ValueError):
        audit_bundle(bundle, tasks)


@pytest.mark.parametrize(
    "field,value", [("result", "999"), ("duplicate", True), ("budget_after", 8), ("charged", False)]
)
def test_event_tampering_is_rejected(tasks, field, value):
    bundle = fixture_bundle(tasks)
    bundle["episodes"][1]["events"][0][field] = value
    with pytest.raises(ValueError, match="event replay"):
        audit_bundle(bundle, tasks)


def test_failure_counts_and_denials_replay(tasks):
    bundle = fixture_bundle(tasks)
    task = tasks[0]
    env = Episode(task, 8, run_id=bundle["run_id"], episode_id="0")
    env.call("invalid-tool", {})
    env.call("calculate", {"op": "div", "a": "1", "b": "0"})
    env.parse_error("broken output")
    env.call("lookup", {}, final_only=True)
    env.finish(reason="final_opportunity_exhausted")
    bundle["episodes"][0] = {"summary": env.summary(), "events": env.events}
    assert audit_bundle(bundle, tasks)["complete"]
    result = compare(bundle, fixture_bundle(tasks, condition="R2"), tasks, replicates=100)
    assert result["metrics"]["accuracy_pp"]["difference"] == -5


def test_missing_is_explicit_and_comparison_refuses(tasks):
    control = fixture_bundle(tasks)
    treatment = fixture_bundle(tasks, condition="R2")
    removed = treatment["episodes"].pop()
    with pytest.raises(ValueError, match="unaccounted"):
        audit_bundle(treatment, tasks)
    treatment["missing"] = [{"task_id": removed["summary"]["task_id"], "reason": "worker_not_run"}]
    audit = audit_bundle(treatment, tasks)
    assert audit["observed"] == 19 and audit["missing"] == 1 and not audit["complete"]
    with pytest.raises(ValueError, match="incomplete coverage"):
        compare(treatment, control, tasks)


def test_duplicate_tasks_rejected(tasks):
    bundle = fixture_bundle(tasks)
    bundle["episodes"].append(copy.deepcopy(bundle["episodes"][0]))
    with pytest.raises(ValueError, match="duplicate observed"):
        audit_bundle(bundle, tasks)


def test_dataset_hash_checked_against_answers(tasks):
    bundle = fixture_bundle(tasks)
    changed = copy.deepcopy(tasks)
    changed[0]["ground_truth"] = "999"
    with pytest.raises(ValueError, match="digest mismatch"):
        audit_bundle(bundle, changed)


@pytest.mark.parametrize(
    "field,value",
    [
        ("protocol_sha256", "a" * 64),
        ("initial_checkpoint_sha256", "b" * 64),
        ("evaluation_seed", 22),
        ("training_seed", 123),
    ],
)
def test_mismatched_paired_protocol_rejected(tasks, field, value):
    treatment = fixture_bundle(tasks, "R2")
    treatment[field] = value
    with pytest.raises(ValueError, match="incompatible paired"):
        compare(treatment, fixture_bundle(tasks), tasks)


def test_known_constant_effect_and_single_cluster(tasks):
    lookup_tasks = [t for t in tasks if t["base_family"] == "B" and t["family_id"] == "B"]
    result = compare(
        fixture_bundle(lookup_tasks, "R2", repeats=2),
        fixture_bundle(lookup_tasks),
        lookup_tasks,
        replicates=100,
    )
    assert result["metrics"]["mean_duplicates"]["difference"] == 2
    assert result["metrics"]["mean_calls"]["difference"] == 2
    assert result["metrics"]["accuracy_pp"]["difference"] == 0
    assert result["metrics"]["mean_duplicates"]["ci95"] is None
    assert result["n_clusters"] == 1


def test_bootstrap_is_paired_reproducible_and_order_independent(tasks):
    treatment, control = fixture_bundle(tasks, "R2", repeats=2), fixture_bundle(tasks)
    a = compare(treatment, control, tasks, replicates=100)
    treatment["episodes"].reverse()
    b = compare(treatment, control, list(reversed(tasks)), replicates=100)
    assert a == b
    assert a["metrics"]["accuracy_pp"]["ci95"] == [0, 0]
    assert 0 <= a["metrics"]["mean_duplicates"]["ci95"][0] <= 2
    assert a["metrics"]["mean_duplicates"]["ci95"][1] <= 2


def test_unequal_clusters_keep_task_weighted_estimand(tasks):
    chosen = [tasks[0], tasks[5], tasks[10], tasks[1]]
    result = compare(
        fixture_bundle(chosen, "R2", repeats=2), fixture_bundle(chosen), chosen, replicates=100
    )
    # Three direct tasks have delta 0; one lookup task has delta 2.
    assert result["metrics"]["mean_duplicates"]["difference"] == 0.5


def test_seed_summary_does_not_pool_task_intervals(tasks):
    comparisons = [
        compare(
            fixture_bundle(tasks, "R2", repeats=2, seed=seed),
            fixture_bundle(tasks, seed=seed),
            tasks,
            replicates=100,
        )
        for seed in (42, 123, 2027)
    ]
    result = summarize_seeds(comparisons)
    assert result["n_seeds"] == 3
    assert result["metrics"]["accuracy_pp"] == {"mean": 0, "range": [0, 0]}
    with pytest.raises(ValueError, match="duplicate training seed"):
        summarize_seeds(comparisons + [comparisons[0]])


def test_model_bundle_requires_actual_cost_fields(tasks):
    bundle = fixture_bundle(tasks)
    bundle["kind"] = "model_evaluation"
    with pytest.raises(ValueError, match="model_generated_tokens"):
        audit_bundle(bundle, tasks)


def test_quantile_interpolation():
    assert quantile([0, 10], 0.25) == 2.5
    assert quantile([4], 0.975) == 4


def test_cli_requires_explicit_scripted_flag_and_refuses_overwrite(tasks, tmp_path):
    task_file = tmp_path / "tasks.jsonl"
    task_file.write_text("".join(json.dumps(t) + "\n" for t in tasks), encoding="utf-8")
    for name, bundle in (
        ("treatment", fixture_bundle(tasks, "R2", repeats=2)),
        ("control", fixture_bundle(tasks)),
    ):
        (tmp_path / f"{name}.json").write_text(json.dumps(bundle), encoding="utf-8")
    output = tmp_path / "report.json"
    command = [
        sys.executable,
        "-m",
        "tooluse.analyze",
        "--tasks",
        str(task_file),
        "--treatment",
        str(tmp_path / "treatment.json"),
        "--control",
        str(tmp_path / "control.json"),
        "--output",
        str(output),
        "--replicates",
        "100",
    ]
    refused = subprocess.run(command, capture_output=True, text=True, check=False)
    assert refused.returncode == 2 and not output.exists()
    command.append("--allow-scripted-fixtures")
    success = subprocess.run(command, capture_output=True, text=True, check=False)
    assert success.returncode == 0, success.stderr
    report = json.loads(Path(output).read_text())
    assert report["analysis"]["kind"] == "scripted_test_fixture"
    again = subprocess.run(command, capture_output=True, text=True, check=False)
    assert again.returncode == 2
