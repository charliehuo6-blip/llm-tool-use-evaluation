"""Execute the frozen local pilot sequentially on one GPU, with persistent progress."""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from tooluse.evaluate import write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--analysis-python", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "logs").mkdir()
    config = json.loads(args.config.read_text())
    state = dict(status="running", started_utc=datetime.now(timezone.utc).isoformat(), completed=[])
    jobs = []
    for c in ["R1", "R2", "R3", "R4"]:
        run = args.output / ("train-" + c)
        jobs.append(
            (
                "train-" + c,
                [
                    sys.executable,
                    "-m",
                    config.get("training_entrypoint", "tooluse.train"),
                    "--config",
                    str(args.config),
                    "--condition",
                    c,
                    "--output",
                    str(run),
                ],
            )
        )
        jobs.append(
            (
                "audit-" + c,
                [
                    sys.executable,
                    "-m",
                    (
                        "tooluse.learning_signal"
                        if "diagnostic_source_sha256" in config
                        else "tooluse.training_audit"
                    ),
                    str(run),
                    "--output",
                    str(run / "independent_replay.json"),
                ],
            )
        )
    for c in ["M0", "M0-SFT", "R1", "R2", "R3", "R4"]:
        command = [
            sys.executable,
            "-m",
            "tooluse.study_evaluate",
            "--checkpoint",
            config["model_path"],
            "--data",
            config["data_path"],
            "--freeze",
            str(args.config),
            "--condition",
            c,
            "--output",
            str(args.output / ("eval-" + c)),
        ]
        if c != "M0":
            adapter = (
                config["initial_adapter"]
                if c == "M0-SFT"
                else str(args.output / ("train-" + c) / "adapter")
            )
            command += ["--adapter", adapter]
        jobs.append(("eval-" + c, command))
    jobs.append(
        (
            "report",
            [
                str(args.analysis_python),
                "-m",
                "tooluse.report",
                "--config",
                str(args.config),
                "--runs",
                str(args.output),
                "--output",
                str(args.report),
            ],
        )
    )
    for name, command in jobs:
        state.update(active_job=name, command=command)
        write_json(args.output / "pipeline.json", state)
        print("START", name, datetime.now(timezone.utc).isoformat(), flush=True)
        with (args.output / "logs" / f"{name}.log").open("w", encoding="utf-8") as log:
            process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        if process.returncode:
            state.update(status="failed", returncode=process.returncode)
            write_json(args.output / "pipeline.json", state)
            raise SystemExit(f"{name} failed; retained logs and artifacts")
        state["completed"].append(name)
        print("DONE", name, flush=True)
    state.update(
        status="completed", active_job=None, finished_utc=datetime.now(timezone.utc).isoformat()
    )
    write_json(args.output / "pipeline.json", state)


if __name__ == "__main__":
    main()
