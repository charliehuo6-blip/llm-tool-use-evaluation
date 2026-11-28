"""Validate and compare two evaluation bundles; fail closed on missing evidence."""

import argparse
import json
from pathlib import Path

from tooluse.audit import audit_bundle
from tooluse.statistics import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--treatment", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=314159)
    parser.add_argument("--allow-scripted-fixtures", action="store_true")
    args = parser.parse_args()
    try:
        tasks = [
            json.loads(line)
            for line in args.tasks.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        treatment, control = [
            json.loads(p.read_text(encoding="utf-8")) for p in (args.treatment, args.control)
        ]
        if not args.allow_scripted_fixtures and any(
            b.get("kind") != "model_evaluation" for b in (treatment, control)
        ):
            raise ValueError("scripted inputs require --allow-scripted-fixtures")
        coverage = {
            "treatment": audit_bundle(treatment, tasks),
            "control": audit_bundle(control, tasks),
        }
        report = {
            "coverage": coverage,
            "analysis": compare(
                treatment,
                control,
                tasks,
                replicates=args.replicates,
                bootstrap_seed=args.bootstrap_seed,
            ),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(2, f"Analysis refused: {exc}\n")
    print(f"Wrote audited comparison ({treatment['kind']}) to {args.output}")


if __name__ == "__main__":
    main()
