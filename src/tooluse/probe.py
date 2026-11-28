"""Read installed package/API compatibility without downloading model weights."""

import argparse
import importlib.metadata
import importlib.util
import inspect
import json
import platform
import subprocess


def probe(import_gpu=False):
    report = {
        "kind": "environment_probe",
        "python": platform.python_version(),
        "platform": platform.system(),
        "packages": {},
        "training_validated": False,
        "model_revision": None,
    }
    for name in ("torch", "transformers", "trl", "peft", "pytest", "ruff"):
        try:
            report["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report["packages"][name] = None
    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        report["nvidia_smi"] = gpu.stdout.strip()
        report["nvidia_smi_exit_code"] = gpu.returncode
    except (FileNotFoundError, subprocess.TimeoutExpired):
        report["nvidia_smi"] = None
    if import_gpu:
        if not all(importlib.util.find_spec(n) for n in ("torch", "transformers", "trl", "peft")):
            report["import_probe"] = "missing_dependencies"
        else:
            try:
                import torch
                from trl import GRPOConfig, GRPOTrainer

                report["cuda_available"] = torch.cuda.is_available()
                report["cuda_version"] = torch.version.cuda
                report["environment_factory_parameter"] = (
                    "environment_factory" in inspect.signature(GRPOTrainer.__init__).parameters
                )
                report["iteration_parameter"] = (
                    "max_tool_calling_iterations" in inspect.signature(GRPOConfig).parameters
                )
                report["import_probe"] = "completed_not_rollout_validated"
            except Exception as exc:
                report["import_probe"] = "failed"
                report["import_error"] = f"{type(exc).__name__}: {exc}"
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--import-gpu", action="store_true")
    args = parser.parse_args()
    print(json.dumps(probe(args.import_gpu), indent=2))


if __name__ == "__main__":
    main()
