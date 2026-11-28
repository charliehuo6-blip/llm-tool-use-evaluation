"""Capture CPU verification results and runtime metadata."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="experiments/verification")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = root / args.output
    output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    commands = [
        ("pytest", [sys.executable, "-m", "pytest", "-q"]),
        ("ruff-check", [sys.executable, "-m", "ruff", "check", "."]),
        ("ruff-format", [sys.executable, "-m", "ruff", "format", "--check", "."]),
        ("probe", [sys.executable, "-m", "tooluse.probe"]),
        (
            "gpu-preflight",
            [
                sys.executable,
                "-m",
                "tooluse.preflight",
                "--output",
                str(output / "gpu-preflight.json"),
            ],
        ),
        (
            "demo",
            [sys.executable, "-m", "tooluse.demo", "--output", str(output / "scripted-demo.json")],
        ),
    ]
    records = []
    with tempfile.TemporaryDirectory() as tmp:
        bank = Path(tmp) / "pilot"
        commands.append(
            ("data", [sys.executable, "-m", "tooluse.generate_data", "--output", str(bank)])
        )
        commands.append(
            (
                "prepare",
                [
                    sys.executable,
                    "-m",
                    "tooluse.prepare",
                    "--data",
                    str(bank),
                    "--output",
                    str(output / "candidate-schedule.json"),
                ],
            )
        )
        for name, command in commands:
            result = subprocess.run(
                command,
                cwd=root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=120,
                check=False,
            )
            (output / f"{name}.txt").write_text(result.stdout + result.stderr, encoding="utf-8")
            passed = result.returncode == 0
            detail = None
            if name == "gpu-preflight":
                artifact = output / "gpu-preflight.json"
                if artifact.exists():
                    readiness = json.loads(artifact.read_text(encoding="utf-8"))["readiness"]
                    detail = readiness
                    expected = 2 if readiness["blockers"] else 0
                    passed = result.returncode == expected
                else:
                    passed = False
            records.append(
                {
                    "check": name,
                    "returncode": result.returncode,
                    "check_passed": passed,
                    "diagnostic": detail,
                }
            )
            print(f"{name}: exit {result.returncode}")
            if not passed:
                print(result.stdout + result.stderr)
        if (bank / "dataset_manifest.json").exists():
            (output / "dataset_manifest.json").write_bytes(
                (bank / "dataset_manifest.json").read_bytes()
            )
    hashes = {}
    for folder in ("src", "tests", "configs", "scripts", "research", ".github"):
        for path in sorted((root / folder).rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                hashes[path.relative_to(root).as_posix()] = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
    for filename in ("pyproject.toml", "uv.lock", "README.md", "LICENSE", "Makefile"):
        hashes[filename] = hashlib.sha256((root / filename).read_bytes()).hexdigest()
    manifest = {
        "kind": "actual_cpu_verification_not_model_experiment",
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.system(),
        "checks": records,
        "source_sha256": hashes,
        "model_training_performed": False,
        "checkpoint": None,
        "gpu_stack_validated": False,
        "status": "passed" if all(r["check_passed"] for r in records) else "failed",
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return int(manifest["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
