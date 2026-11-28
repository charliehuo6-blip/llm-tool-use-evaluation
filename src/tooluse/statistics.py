"""Paired cluster bootstrap for a fixed pair of runs, using only audited rows."""

import random
from collections import defaultdict
from statistics import mean

from tooluse.audit import audit_bundle

METRICS = {
    "accuracy_pp": ("correct", 100),
    "mean_calls": ("charged_calls", 1),
    "mean_duplicates": ("duplicate_calls", 1),
}


def quantile(values, probability):
    """Linearly interpolate adjacent sorted order statistics (type 7)."""
    if not values or not 0 <= probability <= 1:
        raise ValueError("invalid quantile arguments")
    values = sorted(values)
    position = (len(values) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (position - lower) * (values[upper] - values[lower])


def compare(
    treatment, control, tasks, *, replicates=2000, bootstrap_seed=314159, cluster_by="template_id"
):
    if type(replicates) is not int or replicates < 100:
        raise ValueError("use at least 100 bootstrap replicates")
    if cluster_by not in {"template_id", "world_id", "task_id"}:
        raise ValueError("unsupported cluster field")
    coverage = [audit_bundle(b, tasks) for b in (treatment, control)]
    if not all(c["complete"] for c in coverage):
        raise ValueError("incomplete coverage: paired analysis requires all expected tasks")
    for key in (
        "kind",
        "training_seed",
        "evaluation_seed",
        "budget",
        "split",
        "dataset_sha256",
        "protocol_sha256",
        "initial_checkpoint_sha256",
    ):
        if treatment[key] != control[key]:
            raise ValueError(f"incompatible paired runs: {key}")
    if treatment["condition"] == control["condition"]:
        raise ValueError("contrast requires distinct conditions")
    left = {r["summary"]["task_id"]: r["summary"] for r in treatment["episodes"]}
    right = {r["summary"]["task_id"]: r["summary"] for r in control["episodes"]}
    clusters = defaultdict(list)
    for task in sorted(tasks, key=lambda t: t["task_id"]):
        if not isinstance(task.get(cluster_by), str) or not task[cluster_by]:
            raise ValueError("missing cluster identity")
        clusters[task[cluster_by]].append(task["task_id"])
    cluster_keys = sorted(clusters)
    metric_deltas = {
        name: {tid: scale * (left[tid][field] - right[tid][field]) for tid in left}
        for name, (field, scale) in METRICS.items()
    }
    point = {name: mean(deltas.values()) for name, deltas in metric_deltas.items()}
    distributions = {name: [] for name in METRICS}
    # Cluster totals make large runs practical and retain task-weighted estimands.
    totals = {
        name: {c: sum(deltas[t] for t in clusters[c]) for c in cluster_keys}
        for name, deltas in metric_deltas.items()
    }
    if len(clusters) > 1:
        rng = random.Random(bootstrap_seed)
        for _ in range(replicates):
            sampled = rng.choices(cluster_keys, k=len(clusters))
            n = sum(len(clusters[c]) for c in sampled)
            for name in METRICS:
                distributions[name].append(sum(totals[name][c] for c in sampled) / n)
    warnings = []
    if len(clusters) < 10:
        warnings.append("Few clusters: interval precision and coverage may be poor.")
    if len(clusters) == 1:
        warnings.append("One cluster: bootstrap interval is undefined, reported as null.")
    if cluster_by == "task_id":
        warnings.append("Task bootstrap is exploratory and ignores shared-template dependence.")
    return {
        "kind": treatment["kind"],
        "contrast": f"{treatment['condition']}-{control['condition']}",
        "training_seed": treatment["training_seed"],
        "budget": treatment["budget"],
        "split": treatment["split"],
        "n_tasks": len(tasks),
        "n_clusters": len(clusters),
        "dataset_sha256": treatment["dataset_sha256"],
        "protocol_sha256": treatment["protocol_sha256"],
        "initial_checkpoint_sha256": treatment["initial_checkpoint_sha256"],
        "evaluation_seed": treatment["evaluation_seed"],
        "cluster_by": cluster_by,
        "replicates": replicates,
        "bootstrap_seed": bootstrap_seed,
        "interval": "95% percentile paired cluster bootstrap; fixed training runs only",
        "metrics": {
            name: {
                "difference": value,
                "ci95": [quantile(distributions[name], 0.025), quantile(distributions[name], 0.975)]
                if distributions[name]
                else None,
            }
            for name, value in point.items()
        },
        "warnings": warnings,
    }


def summarize_seeds(comparisons):
    if not comparisons:
        raise ValueError("no paired runs")
    first = comparisons[0]
    seeds = [r["training_seed"] for r in comparisons]
    if len(set(seeds)) != len(seeds):
        raise ValueError("duplicate training seed")
    for result in comparisons:
        for key in (
            "kind",
            "contrast",
            "budget",
            "split",
            "n_tasks",
            "cluster_by",
            "dataset_sha256",
            "protocol_sha256",
            "initial_checkpoint_sha256",
            "evaluation_seed",
        ):
            if result[key] != first[key]:
                raise ValueError(f"incompatible seed summaries: {key}")
    return {
        "kind": first["kind"],
        "contrast": first["contrast"],
        "n_seeds": len(seeds),
        "training_seeds": sorted(seeds),
        "inference_scope": "descriptive across seeds; task CIs are not seed CIs",
        "metrics": {
            name: {
                "mean": mean(r["metrics"][name]["difference"] for r in comparisons),
                "range": [
                    min(r["metrics"][name]["difference"] for r in comparisons),
                    max(r["metrics"][name]["difference"] for r in comparisons),
                ],
            }
            for name in METRICS
        },
    }
