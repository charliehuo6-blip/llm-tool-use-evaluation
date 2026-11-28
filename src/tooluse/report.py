"""Audit completed pilot bundles, calculate paired contrasts, and render real-data figures."""

import argparse
import json
import random
from pathlib import Path

from tooluse.audit import audit_bundle
from tooluse.evaluate import write_json
from tooluse.metrics import summarize
from tooluse.statistics import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conditions = ["M0", "M0-SFT", "R1", "R2", "R3", "R4"]
    config = json.loads(args.config.read_text())
    bundles, tasks, metrics = {}, {}, {}
    for condition in conditions:
        for folder in sorted((args.runs / ("eval-" + condition)).glob("*-k*")):
            bundle = json.loads((folder / "bundle.json").read_text())
            cohort = json.loads((folder / "selected_tasks.json").read_text())
            if not audit_bundle(bundle, cohort)["complete"]:
                raise ValueError("incomplete evaluation")
            key = (condition, bundle["split"], bundle["budget"])
            bundles[key], tasks[key] = bundle, cohort
            metrics[key] = summarize([r["summary"] for r in bundle["episodes"]])
    expected = {(c, j["split"], j["budget"]) for c in conditions for j in config["evaluation_jobs"]}
    if set(bundles) != expected:
        raise ValueError("missing or unexpected evaluation jobs")
    contrasts = []
    for split in ["test_id", "test_ood", "adversarial"]:
        for budget in [2, 8]:
            for treatment, control in [("R2", "R1"), ("R3", "R1"), ("R4", "R3")]:
                a, b = (treatment, split, budget), (control, split, budget)
                contrasts.append(compare(bundles[a], bundles[b], tasks[a]))
    write_json(args.output / "paired_contrasts.json", contrasts)
    write_json(
        args.output / "metrics.json",
        [dict(condition=k[0], split=k[1], budget=k[2], **v) for k, v in metrics.items()],
    )
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(args.output / (name + ".png"), dpi=160)
        fig.savefig(args.output / (name + ".svg"))
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    train_manifest, learning_signal = {}, []
    for condition, ax in zip(conditions[2:], axes.flat, strict=True):
        directory = args.runs / ("train-" + condition)
        manifest = json.loads((directory / "run_manifest.json").read_text())
        if manifest["status"] != "passed":
            raise ValueError("training evidence gate failed")
        train_manifest[condition] = manifest
        if manifest["groups"] != train_manifest["R1"]["groups"]:
            raise ValueError("conditions used different prompt schedules")
        logs = json.loads((directory / "training_logs.json").read_text())
        logs = [r for r in logs if "reward" in r]
        records = [
            json.loads(line) for line in (directory / "rollouts.jsonl").read_text().splitlines()
        ]
        groups = {}
        for r in records:
            groups.setdefault(r["summary"]["group_id"], []).append(r)
        learning_signal.append(
            dict(
                condition=condition,
                groups=len(groups),
                zero_reward_variance_groups=sum(
                    len({r["summary"]["rewards"][condition] for r in group}) == 1
                    for group in groups.values()
                ),
                identical_model_text_groups=sum(
                    len({tuple(t["model_text"] for t in r["turns"]) for r in group}) == 1
                    for group in groups.values()
                ),
                nonzero_gradient_steps=manifest["nonzero_gradient_steps"],
                changed_adapter_tensors=manifest["adapter_tensors_changed"],
                adapter_sha256=manifest["adapter_sha256"],
            )
        )
        ax.plot([r["step"] for r in logs], [r["reward"] for r in logs], marker=".")
        ax.set(title=condition + ": own training reward", xlabel="Optimizer step", ylabel="Reward")
    save(fig, "01-training-rewards")
    write_json(args.output / "learning_signal.json", learning_signal)
    fig, ax = plt.subplots(figsize=(8, 5))
    curves = {}
    for c in conditions:
        curve = tuple(100 * metrics[c, "test_id", k]["accuracy"] for k in [0, 1, 2, 4, 8])
        curves.setdefault(curve, []).append(c)
    for curve, names in curves.items():
        ax.plot(
            [0, 1, 2, 4, 8],
            curve,
            marker="o",
            label=" / ".join(names),
        )
    ax.set(
        xlabel="Tool-request budget K", ylabel="Accuracy (%)", title="ID budget curve (single seed)"
    )
    ax.legend(ncol=3)
    save(fig, "02-budget-curves")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for i, c in enumerate(conditions[2:]):
        records = [r["summary"] for r in bundles[c, "test_id", 8]["episodes"]]
        family = [summarize([r for r in records if r["family_id"] == f]) for f in "ABCDE"]
        for ax, field in zip(axes, ["mean_calls", "mean_duplicates"], strict=True):
            ax.bar(
                [j + i * 0.18 for j in range(5)], [r[field] for r in family], width=0.18, label=c
            )
            ax.set_xticks([j + 0.27 for j in range(5)], list("ABCDE"))
            ax.set(ylabel=field, xlabel="Family", title="ID, K=8")
    axes[0].legend()
    if all(metrics[c, "test_id", 8]["mean_duplicates"] == 0 for c in conditions[2:]):
        axes[1].set_ylim(0, 1)
        axes[1].text(
            0.5,
            0.5,
            "No successful duplicate calls observed",
            ha="center",
            transform=axes[1].transAxes,
        )
    save(fig, "03-family-resource-use")
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, c in enumerate(conditions):
        ax.bar(
            [j + i * 0.12 for j in range(3)],
            [100 * metrics[c, s, 8]["accuracy"] for s in ["test_id", "test_ood", "adversarial"]],
            width=0.12,
            label=c,
        )
    ax.set_xticks([j + 0.3 for j in range(3)], ["ID", "OOD wording", "Adversarial"])
    ax.set(ylabel="Accuracy (%)", title="Split comparison at K=8")
    ax.legend(ncol=3)
    save(fig, "04-split-comparison")
    fig, ax = plt.subplots(figsize=(8, 5))
    points = {}
    for c in conditions:
        m = metrics[c, "test_id", 8]
        points.setdefault((m["mean_calls"], 100 * m["accuracy"]), []).append(c)
    for point, names in points.items():
        ax.scatter(*point)
        ax.annotate(", ".join(names), point, xytext=(4, 4), textcoords="offset points")
    ax.margins(x=0.3, y=0.2)
    ax.set(xlabel="Charged calls / task", ylabel="Accuracy (%)", title="ID resource trade-off, K=8")
    save(fig, "05-accuracy-calls")
    fig, ax = plt.subplots(figsize=(8, 5))
    lambdas = [0, 0.01, 0.03, 0.05, 0.1]
    curves = {}
    for c in conditions:
        m = metrics[c, "test_id", 8]
        curve = tuple(m["accuracy"] - x * m["mean_calls"] for x in lambdas)
        curves.setdefault(curve, []).append(c)
    for curve, names in curves.items():
        ax.plot(lambdas, curve, marker=".", label=" / ".join(names))
    ax.set(
        xlabel="Call-cost weight (not dollars)",
        ylabel="Accuracy - weight * calls",
        title="ID utility sensitivity, K=8",
    )
    ax.legend(ncol=3)
    save(fig, "06-utility")
    cases, case_counts = [], []
    rng = random.Random(42)
    for c in conditions:
        for category in ["duplicates", "parse_errors", "execution_failure", "wrong_answer"]:
            pool = []
            for (condition, split, budget), bundle in bundles.items():
                if condition != c or budget != 8:
                    continue
                for record in bundle["episodes"]:
                    s = record["summary"]
                    eligible = {
                        "duplicates": s["duplicate_calls"] > 0,
                        "parse_errors": s["parse_errors"] > 0,
                        "execution_failure": any(e["status"] == "failed" for e in record["events"]),
                        "wrong_answer": not s["correct"],
                    }[category]
                    if eligible:
                        pool.append(
                            dict(condition=c, split=split, category=category, record=record)
                        )
            case_counts.append(dict(condition=c, category=category, eligible=len(pool)))
            cases.extend(rng.sample(pool, min(5, len(pool))))
    write_json(args.output / "failure_cases.json", cases)
    write_json(args.output / "failure_case_counts.json", case_counts)
    text = "# Local single-seed pilot report\n\n"
    text += "This is a compute-reduced pilot, not confirmation of the original multi-seed study.\n"
    text += "All observed failures remain in denominators. The OOD axis is wording only.\n\n"
    text += "| Model | ID @2 | ID @8 | OOD @8 | Adversarial @8 | ID calls @8 | ID duplicates @8 |\n"
    text += "|---|---:|---:|---:|---:|---:|---:|\n"
    for c in conditions:
        vals = [
            100 * metrics[c, s, k]["accuracy"]
            for s, k in [("test_id", 2), ("test_id", 8), ("test_ood", 8), ("adversarial", 8)]
        ]
        m = metrics[c, "test_id", 8]
        text += (
            f"| {c} | "
            + " | ".join(f"{v:.1f}%" for v in vals)
            + f" | {m['mean_calls']:.3f} | {m['mean_duplicates']:.3f} |\n"
        )
    text += (
        "\n## Training evidence\n\n| Condition | Steps | Nonzero gradient steps | "
        "Changed adapter tensors |\n|---|---:|---:|---:|\n"
    )
    for c, m in train_manifest.items():
        text += (
            f"| {c} | {m['actual_steps']} | {m['nonzero_gradient_steps']} | "
            f"{m['adapter_tensors_changed']} |\n"
        )
    zero_groups = sum(r["zero_reward_variance_groups"] for r in learning_signal)
    all_groups = sum(r["groups"] for r in learning_signal)
    text += (
        f"\n{zero_groups}/{all_groups} sampled groups had identical terminal rewards within "
        f"the group. With G={config['training']['group_size']}, equal returns give zero "
        "relative reward advantages. "
        "The saved diagnostics also distinguish identical text from different text with "
        "equal rewards; see learning_signal.json.\n"
    )
    text += "\n## Interpretation and limits\n\n"
    unchanged = [c for c, m in train_manifest.items() if m["adapter_tensors_changed"] == 0]
    if unchanged:
        text += (
            "**No adapter parameters changed in " + ", ".join(unchanged) + ".** "
            "Executed optimizer steps are not evidence of effective learning. "
            "Inspect group reward variance and gradient logs: unchanged checkpoints cannot "
            "identify the effects of learning under alternative reward definitions. "
            "Identical evaluation outcomes therefore do not establish reward equivalence.\n\n"
        )
    text += "Paired template-cluster bootstrap contrasts are in paired_contrasts.json. "
    text += "Few templates and one training seed make intervals exploratory; they do not measure "
    text += (
        "training-seed uncertainty. Small updates or null effects do not disprove the hypotheses. "
    )
    text += "Raw training rewards have different scales and must not be compared as capability. "
    text += (
        "Model inference uses merged BF16 adapters; rounding can differ from "
        "unmerged development runs.\n"
    )
    text += "\nAll four conditions share the SFT checkpoint, prompt order and seed, "
    text += (
        "optimizer schedule and rollout limits. Equal rollout counts need not mean equal compute. "
    )
    text += (
        "K=0 tasks requiring hidden records may be impossible; "
        "that is an intentional budget condition.\n"
    )
    for filename in sorted(args.output.glob("*.png")):
        text += f"\n![{filename.stem}]({filename.name})\n"
    (args.output / "report.md").write_text(text, encoding="utf-8")
    print("Report and six figures generated from audited model logs.", flush=True)


if __name__ == "__main__":
    main()
