"""CPU replay of the case-study evidence and the frozen-policy sampling probe."""

import hashlib
import json
from pathlib import Path

from tooluse.audit import canonical_json
from tooluse.grpo_doctor import from_run, inspect_groups
from tooluse.sampling_probe import analyze


def main():
    portable = json.loads(Path("reports/diagnostic-case-study/portable-smoke.json").read_text())
    if (
        portable["source_sha256"]
        != hashlib.sha256(Path("src/tooluse/grpo_doctor.py").read_bytes()).hexdigest()
    ):
        raise ValueError("portable smoke source drift")
    fixture = inspect_groups(
        [json.loads(s) for s in Path("examples/grpo-doctor/groups.jsonl").read_text().splitlines()]
    )
    fixture.pop("groups")
    fixture["evidence_source"] = "external self-reported telemetry; not independently replayed"
    if canonical_json(fixture) != canonical_json(portable["result"]):
        raise ValueError("portable fixture report drift")
    for label, run in [("old", "local-pilot-v1"), ("new", "local-g8-v2")]:
        actual = from_run(Path("experiments") / run / "train-R1")
        recorded = json.loads(
            (Path("reports/diagnostic-case-study") / f"{label}-r1-doctor.json").read_text()
        )
        if canonical_json(actual) != canonical_json(recorded):
            raise ValueError(f"{label} diagnostic report drift")
    folder = Path("experiments/sampling-probe-v1")
    actual = analyze(folder)
    recorded = json.loads((folder / "analysis.json").read_text())
    if canonical_json(actual) != canonical_json(recorded):
        raise ValueError("sampling analysis drift")
    print(
        "Case-study audit passed: old/new R1 evidence and "
        f"{actual['episodes_replayed']} probe episodes."
    )


if __name__ == "__main__":
    main()
