import json
import shutil
from pathlib import Path

import pytest

from tooluse.learning_signal import normalized_advantages, summarize_run


def test_equal_rewards_have_no_policy_signal_even_when_nonzero():
    assert normalized_advantages([1.16, 1.16]) == [0.0, 0.0]
    assert normalized_advantages([0.0] * 8) == [0.0] * 8


def test_real_success_failure_contrast_produces_signed_signal():
    values = normalized_advantages([0.0, 1.0])
    assert values == pytest.approx([-0.7070067953, 0.7070067953])
    assert sum(values) == pytest.approx(0.0)


@pytest.mark.parametrize("rewards", [[1.0], [0.0, float("nan")]])
def test_invalid_group_rejected(rewards):
    with pytest.raises(ValueError):
        normalized_advantages(rewards)


def test_recorded_advantages_must_match_replayed_rewards(tmp_path):
    source = Path(__file__).resolve().parents[1] / "experiments/local-pilot-v1/train-R1"
    for name in ("run_manifest.json", "train_tasks.json", "rollouts.jsonl"):
        shutil.copyfile(source / name, tmp_path / name)
    # The real archived run has equal rewards in every group.
    rows = [{"step": step, "advantages": [0.0, 0.0]} for step in range(20)]
    recorded = tmp_path / "actual_advantages.jsonl"

    def save():
        recorded.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")

    save()
    assert summarize_run(tmp_path)["actual_advantages_verified"]
    rows[0]["advantages"][0] = 0.5
    save()
    with pytest.raises(ValueError, match="disagree"):
        summarize_run(tmp_path)
    rows[0]["advantages"][0] = 0.0
    rows.append({"step": 999, "advantages": [0.0]})
    save()
    with pytest.raises(ValueError, match="count, step or value"):
        summarize_run(tmp_path)
