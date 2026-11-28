import json
from pathlib import Path

import pytest

from tooluse.audit import task_digest
from tooluse.environment import Episode
from tooluse.sampling_probe import analyze, sha, write


@pytest.fixture
def probe(tmp_path):
    # Synthetic audit fixture, never published as a model experiment.
    task = json.loads(Path("experiments/local-pilot-v1/train-R1/train_tasks.json").read_text())[0]
    cfg = dict(
        tasks=[task],
        task_digest=task_digest([task]),
        sources={},
        sampling_seeds=[42, 123, 2027],
        prefixes=[2, 4, 8],
        repeat_control=dict(task_id=task["task_id"], sampling_seed=42),
    )
    write(tmp_path / "protocol.json", cfg)
    blocks = [
        dict(task_id=task["task_id"], sampling_seed=s, repeat=False) for s in cfg["sampling_seeds"]
    ]
    blocks.append(dict(task_id=task["task_id"], sampling_seed=42, repeat=True))
    write(
        tmp_path / "runtime.json",
        dict(
            status="completed",
            parameter_hash_before="same",
            parameter_hash_after="same",
            config_sha256=sha(tmp_path / "protocol.json"),
            blocks=blocks,
        ),
    )
    rows = []
    for group in range(4):
        for i in range(8):
            env = Episode(
                task, 8, run_id="fixture", episode_id=str(group * 8 + i), group_id=str(group)
            )
            env.finish("0")
            summary = env.summary()
            summary.update(model_generated_tokens=1, environment_tokens=0)
            rows.append(
                dict(
                    summary=summary,
                    events=[],
                    policy_loss_mask=[1],
                    completion_ids=[42],
                    turns=[dict(generated_tokens=1)],
                )
            )
    path = tmp_path / "rollouts.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return tmp_path, rows


def test_repeat_excluded_from_primary_denominator(probe):
    folder, _ = probe
    result = analyze(folder)
    assert result["episodes_replayed"] == 32
    assert result["same_seed_repeat_token_identical"]
    assert all(r["total_blocks"] == 3 for r in result["summaries"])


@pytest.mark.parametrize("damage", ["missing", "reward", "mask", "duplicate_id"])
def test_corrupted_probe_rejected(probe, damage):
    folder, rows = probe
    if damage == "missing":
        rows.pop()
    elif damage == "reward":
        rows[0]["summary"]["rewards"]["R1"] = 999
    elif damage == "mask":
        rows[0]["policy_loss_mask"] = [0]
    else:
        rows[1]["summary"]["episode_id"] = rows[0]["summary"]["episode_id"]
    (folder / "rollouts.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    with pytest.raises(ValueError):
        analyze(folder)
