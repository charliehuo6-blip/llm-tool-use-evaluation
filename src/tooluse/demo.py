"""Deterministic scripted demonstrations, explicitly NOT model experiments."""

import argparse
import json
from decimal import Decimal
from pathlib import Path

from tooluse.environment import Episode
from tooluse.generate_data import generate


def oracle_episode(task, budget=8, *, repeats=0, run_id="scripted-demo", episode_id="0"):
    env = Episode(task, budget, run_id=run_id, episode_id=episode_id)
    values = []
    for request in task["oracle_lookups"]:
        result = env.call("lookup", request)
        if result["status"] != "success":
            env.finish(reason="oracle_insufficient_budget")
            return env
        values.append(Decimal(result["result"]))
    if task["base_family"] == "A":
        answer = str(max(Decimal(x) for x in task["operands"]))
    elif task["base_family"] == "C":
        a, b = (Decimal(x) for x in task["operands"])
        answer = str(a * b)
    elif task["base_family"] == "B":
        answer = str(values[0])
    else:
        answer = str(values[0] * values[1])
    if task["oracle_lookups"]:
        for _ in range(repeats):
            env.call("lookup", task["oracle_lookups"][0])
    env.finish(answer)
    return env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="experiments/local/demo.json")
    args = parser.parse_args()
    task = list(generate("validation", 2))[1]
    episodes = [oracle_episode(task, repeats=r, episode_id=str(r)) for r in (0, 7)]
    result = {
        "kind": "scripted_environment_demo_not_model_results",
        "episodes": [{"summary": e.summary(), "events": e.events} for e in episodes],
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps([e.summary() for e in episodes], indent=2))


if __name__ == "__main__":
    main()
