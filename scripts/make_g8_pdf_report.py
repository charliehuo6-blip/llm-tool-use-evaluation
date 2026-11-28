"""Render a technical brief from completed, audited local-pilot artifacts.

Optional dependency: reportlab. Run after tooluse.report; never invent missing results.
"""

import argparse
import json
from html import escape
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new PDF path")
    rows = json.loads((args.report / "metrics.json").read_text())
    metrics = {(r["condition"], r["split"], r["budget"]): r for r in rows}
    cs = ["M0", "M0-SFT", "R1", "R2", "R3", "R4"]
    trained = {
        c: json.loads((args.runs / ("train-" + c) / "run_manifest.json").read_text())
        for c in cs[2:]
    }
    if any(m["status"] != "passed" for m in trained.values()):
        raise ValueError("training gate incomplete")
    training_duplicates = sum(
        json.loads(line)["summary"]["duplicate_calls"]
        for c in cs[2:]
        for line in (args.runs / ("train-" + c) / "rollouts.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="Subtitle",
            fontName="Helvetica",
            fontSize=11,
            leading=15,
            spaceAfter=10,
            textColor=colors.HexColor("#526475"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="BodySmall",
            fontName="Helvetica",
            fontSize=9.5,
            leading=13,
            spaceAfter=8,
            textColor=colors.HexColor("#243444"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="Subhead",
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=17,
            spaceBefore=8,
            spaceAfter=8,
            textColor=colors.HexColor("#12394a"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="CaptionSmall",
            fontName="Helvetica",
            fontSize=8,
            leading=11,
            spaceAfter=10,
            textColor=colors.HexColor("#526475"),
        )
    )
    story = []

    def para(text, style="BodySmall"):
        story.append(Paragraph(text, styles[style]))

    def heading(text):
        para(text, "Subhead")

    def table(data, widths=None):
        widths = [w * 490 / sum(widths) for w in widths] if widths else None
        t = Table(data, colWidths=widths, hAlign="LEFT", repeatRows=1)
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#12394a")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                    ("TOPPADDING", (0, 0), (-1, -1), 7),
                    (
                        "ROWBACKGROUNDS",
                        (0, 1),
                        (-1, -1),
                        [colors.HexColor("#f0f5f7"), colors.white],
                    ),
                    ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#12394a")),
                ]
            )
        )
        story.append(t)
        story.append(Spacer(1, 10))

    def figure(name, width=490):
        image = Image(str(args.report / (name + ".png")))
        image.drawHeight = image.imageHeight * width / image.imageWidth
        image.drawWidth = width
        story.append(image)

    def new_page(title):
        story.append(PageBreak())
        heading(title)

    para("LLM Tool-Use Evaluation", "Title")
    para("Controlled G=8 comparison | Qwen2.5-1.5B-Instruct | November 2026", "Subtitle")
    story.append(Spacer(1, 12))
    heading("What this release establishes")
    para(
        "An end-to-end, local-GPU experiment: synthetic isolated tools, shared SFT initialization, "
        "four actual GRPO reward conditions, independent budgeted evaluation, replay audits and "
        "reproducible analysis. This is a small exploratory pilot, not the proposed "
        "multi-seed study."
    )
    data = [["Model", "ID @2", "ID @8", "OOD @8", "Adv. @8", "Calls @8", "Dup. @8"]]
    for c in cs:
        m = metrics[c, "test_id", 8]
        data.append(
            [c]
            + [
                f"{100 * metrics[c, s, k]['accuracy']:.1f}%"
                for s, k in [("test_id", 2), ("test_id", 8), ("test_ood", 8), ("adversarial", 8)]
            ]
            + [f"{m['mean_calls']:.2f}", f"{m['mean_duplicates']:.2f}"]
        )
    table(data, [62, 65, 65, 70, 70, 70, 70])
    para(
        "Calls and duplicates are per task on ID at K=8. ID/OOD each use 20 tasks; adversarial "
        "uses 10. Each percentage is a point estimate from the fixed cohort.",
        "CaptionSmall",
    )
    r2, r1 = metrics["R2", "test_id", 8], metrics["R1", "test_id", 8]
    delta = r2["mean_duplicates"] - r1["mean_duplicates"]
    acc = 100 * (metrics["R2", "test_id", 2]["accuracy"] - metrics["R1", "test_id", 2]["accuracy"])
    heading("Primary exploratory observations")
    unchanged = [c for c, m in trained.items() if m["adapter_tensors_changed"] == 0]
    if unchanged:
        para(
            "<b>No adapter parameters changed in " + ", ".join(unchanged) + ".</b> "
            "These runs executed optimizer steps without effective parameter updates. "
            "Their evaluation cannot establish that reward designs are equivalent."
        )
    para(
        f"R2 minus R1: <b>{acc:+.1f} percentage points</b> in ID Accuracy@2 and "
        f"<b>{delta:+.3f} successful duplicates/task</b> in ID at K=8. "
        "These observations describe this cohort and seed; they do not establish a "
        "general reward effect."
    )
    if training_duplicates == 0:
        para(
            "<b>No successful duplicate calls occurred in the training trajectories.</b> "
            "R4's added duplicate penalty was therefore inactive. R3/R4 differences cannot "
            "establish a duplicate-penalty effect; same-seed numerical/run variability "
            "is not quantified by task bootstrap intervals."
        )
    else:
        para(f"Training trajectories contain {training_duplicates} successful duplicate calls.")
    para("Repository: https://github.com/charliehuo6-blip/llm-tool-use-evaluation", "CaptionSmall")
    new_page("Methods and frozen scope")
    para(
        "Base: Qwen2.5-1.5B-Instruct, revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306. "
        "Hardware: RTX 3060 Laptop, 6 GB. Torch 2.11.0+cu128, Transformers 5.24.1, TRL 1.19.0, "
        "PEFT 0.22.0. Exact snapshots and content fingerprints accompany each run."
    )
    heading("Environment and reward")
    table(
        [
            ["Condition", "Terminal reward"],
            ["R1", "C"],
            ["R2", "C + 0.08 V"],
            ["R3", "C - 0.03 N"],
            ["R4", "C - 0.03 N - 0.05 D"],
        ],
        [90, 422],
    )
    para(
        "C is exact final-answer correctness; N counts charged requests, including invalid and "
        "failed requests; V counts successful requests; D counts repeated successful normalized "
        "tool/argument pairs within the same episode. Denials are not charged. Tool worlds are "
        "synthetic and immutable, and hidden records are never supplied in the "
        "initial model prompt."
    )
    heading("Training")
    para(
        "Shared SFT: 128 unique training tasks, six epochs (768 exposures), rank 8, LR 2e-4, "
        "assistant-only targets. GRPO: four conditions, seed 42, 20 optimizer steps each, G=8, "
        "batch 1 / accumulation 8, LR 1e-5, beta .04, sampling temperature 1. The "
        "copied KL reference "
        "and initial adapter are checked for equality; frozen weights are "
        "fingerprinted before/after."
    )
    heading("Evaluation and resource limits")
    para(
        "Six models: raw M0, shared M0-SFT, R1-R4. Greedy merged-BF16 inference, batch up to four. "
        "ID: 20 tasks at K=0,1,2,4,8; OOD wording: 20 at K=2,8; adversarial: 10 at K=2,8. "
        "Total: 960 fresh test episodes. A 512 generated-token cap and reserved final opportunity "
        "apply uniformly; eight regular turns, 96 tokens per turn. Context: 1536 in training, "
        "2048 in evaluation. The source, cohorts, shared initialization and settings were frozen "
        "before condition training and test inference. The test task IDs are disjoint from "
        "the v0.1.0 evaluation; its percentages are not a paired baseline for this release."
    )
    para(
        "All observed failures remain in denominators. Missing infrastructure cases "
        "prevent complete "
        "paired analysis. OOD means held-out wording only, not new domains or compositions."
    )
    new_page("Actual training evidence")
    figure("01-training-rewards", 490)
    para(
        "Each panel uses its own reward definition. Raw reward magnitudes across conditions are "
        "not comparable measures of capability. No interim test scores were used to "
        "select updates.",
        "CaptionSmall",
    )
    table(
        [["Condition", "Steps", "Nonzero gradient steps", "Changed tensors"]]
        + [
            [c, m["actual_steps"], m["nonzero_gradient_steps"], m["adapter_tensors_changed"]]
            for c, m in trained.items()
        ],
        [90, 80, 180, 162],
    )
    signal = json.loads((args.report / "learning_signal.json").read_text())
    para(
        f"{sum(r['zero_reward_variance_groups'] for r in signal)}/"
        f"{sum(r['groups'] for r in signal)} sampled groups had identical terminal rewards "
        "within each group. Equal returns provide zero relative reward advantages at G=8. "
        "This diagnostic measures the absence of a sampled learning signal, not the "
        "absence of a possible reward-design effect under other training conditions."
    )
    para(
        "Saved adapters pass exact reload checks. CPU replay audits events, terminal scores, "
        "task groups and policy/environment token masks. Zero-variance groups and zero-gradient "
        "steps remain in the evidence. Twenty steps and one seed still limit exploration "
        "and inference."
    )
    eval_runtime = [
        json.loads((args.runs / ("eval-" + c) / "runtime.json").read_text()) for c in cs
    ]
    compute_note = (
        f"Four training runs: {sum(m['elapsed_seconds'] for m in trained.values()):.1f} "
        "seconds of recorded run wall time, including loading/checks. "
        f"Six evaluation runs: {sum(m['elapsed_seconds'] for m in eval_runtime):.1f} "
        "seconds after model loading. Peak allocated training CUDA memory: "
        f"{max(m['peak_allocated_mib'] for m in trained.values()):.0f} MiB. "
        "These totals exclude development and are not exclusive-device speed benchmarks."
    )
    if (args.runs / "runtime-notes.json").exists():
        compute_note += (
            " An unexplained workstation/tool delay overlapped R3: one 112-token episode "
            "recorded about 832 seconds. The wall-time totals include this delay."
        )
    new_page("Accuracy under budgets and split shifts")
    figure("02-budget-curves", 470)
    para(
        "Fresh trajectories at every budget; the same fixed ID cohort is used along the curve.",
        "CaptionSmall",
    )
    figure("04-split-comparison", 470)
    para(
        "Small cohort percentages are exploratory. K=0 hides records that some tasks require.",
        "CaptionSmall",
    )
    new_page("Tool use and the accuracy/resource trade-off")
    figure("03-family-resource-use", 490)
    para(
        "A: comparison; B: lookup; C: visible arithmetic; D: two lookups and arithmetic; "
        "E: distractors. Duplicates count repeated successful calls only.",
        "CaptionSmall",
    )
    figure("05-accuracy-calls", 470)
    para(
        "Points may overlap when conditions produce identical outcomes. Complete numeric values "
        "and paired contrasts remain available in JSON. Calls are not equivalent to elapsed time.",
        "CaptionSmall",
    )
    new_page("Utility, uncertainty and reproducibility")
    figure("06-utility", 470)
    para(
        "Utility is accuracy minus a hypothetical weight times calls/task. The weight is not a "
        "dollar price or an estimated deployment cost.",
        "CaptionSmall",
    )
    heading("Limits")
    para(
        "One training seed, few wording templates, synthetic payroll tasks, 20 GRPO steps and "
        "small test subsets limit interpretation. Template-cluster bootstrap intervals (2,000 "
        "replicates, seed 314159) measure a limited task uncertainty, not "
        "training-seed uncertainty. "
        "Null or small effects do not refute the hypotheses. There are no interim "
        "validation curves "
        "for the reward conditions, so reward-versus-capability divergence over "
        "training is not established."
    )
    para(
        "Development selected the stronger SFT using validation. Calculator-free SFT targets favor "
        "mental arithmetic; that starting-policy choice is shared across conditions. "
        "The workstation "
        "was used interactively, so timings are descriptive rather than exclusive-GPU benchmarks."
    )
    heading("Reproduce and inspect")
    para(
        "Start with research/g8-comparison.md and configs/local-g8-v2.json. Run "
        "tooluse.learning_signal "
        "for training traces, tooluse.report for audited analysis and six figures, "
        "and pytest for the "
        "CPU contracts. reports/local-g8-v2 contains metrics, paired contrasts and"
        " deterministic "
        "failure samples. Public base weights retain their upstream Apache-2.0 license; original "
        "code and synthetic data use Apache-2.0."
    )

    new_page("Recorded failure examples")
    para(
        "Illustrative examples from the deterministic failure sample (seed 42, at most five "
        "per condition/category at K=8). Selection below takes the first available raw-model "
        "parse failure, raw-model wrong answer and R1 wrong answer. These are not prevalence "
        "estimates; full counts and event records accompany the report."
    )
    cases = json.loads((args.report / "failure_cases.json").read_text())
    for condition, category in [
        ("M0", "parse_errors"),
        ("M0", "wrong_answer"),
        ("R1", "wrong_answer"),
    ]:
        candidates = [c for c in cases if c["condition"] == condition and c["category"] == category]
        heading(condition + " / " + category.replace("_", " "))
        if not candidates:
            para("No example was observed in this category.")
            continue
        case = candidates[0]
        record = case["record"]
        summary = record["summary"]
        cohort = json.loads(
            (
                args.runs / ("eval-" + condition) / (case["split"] + "-k8") / "selected_tasks.json"
            ).read_text()
        )
        task = next(t for t in cohort if t["task_id"] == summary["task_id"])
        para(escape(task["task_id"] + ": " + task["question"]))
        para(
            "Expected: <b>"
            + escape(str(task["ground_truth"]))
            + "</b>; recorded final: <b>"
            + escape(str(summary["final_answer"]))
            + "</b>. Charged calls: "
            + str(summary["charged_calls"])
            + "; duplicates: "
            + str(summary["duplicate_calls"])
            + "; parse errors: "
            + str(summary["parse_errors"])
            + "."
        )
        turns = record.get("turns", [])
        if turns:
            excerpt = turns[-1]["model_text"]
            shortened = excerpt[:240] + (" [...]" if len(excerpt) > 240 else "")
            para("Last model turn (excerpt): " + escape(shortened), "CaptionSmall")
    para(
        "A wrong answer after valid tool execution is a model capability error, distinct from "
        "an execution failure. Repeated-call reward exploitation cannot be inferred merely "
        "from an incorrect answer or from this selected sample.",
        "CaptionSmall",
    )

    new_page("References and release record")
    para(
        "These sources provide methodological context; this pilot does not reproduce their "
        "benchmarks or claim their improvements. The 2026 arXiv entries are treated as "
        "preprints. Official abstract/metadata pages were checked on November 27, 2026."
    )
    references = [
        (
            "Shao et al. (2024)",
            "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models",
            "2402.03300",
        ),
        ("Qian et al. (2025)", "ToolRL: Reward is All Tool Learning Needs", "2504.13958"),
        (
            "Liu et al. (2026)",
            "On Effectiveness and Efficiency of Agentic Tool-calling and RL Training",
            "2606.00135",
        ),
        (
            "Sun et al. (2026)",
            "LLM Agents Already Know When to Call Tools -- Even Without Reasoning",
            "2605.09252",
        ),
        (
            "Ye et al. (2026)",
            "CARE-PO: Controllable Tool-Call Efficiency for LLM Agents",
            "2611.12125",
        ),
    ]
    for author, title, arxiv_id in references:
        para(escape(author + ". " + title + "."))
        para("https://arxiv.org/abs/" + arxiv_id, "CaptionSmall")
    heading("Implementation sources")
    para("Qwen model card: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct")
    para("TRL GRPO: https://huggingface.co/docs/trl/grpo_trainer")
    para("PEFT LoRA: https://huggingface.co/docs/peft/package_reference/lora")
    heading("Release v0.2.0")
    para(compute_note)
    para(
        "Original code and synthetic data: Apache-2.0. Report generated from completed local "
        "pilot artifacts with ReportLab 4.4.9; figures use the locked Matplotlib environment. "
        "The repository includes the experiment freeze, manifests, full model/tool traces, "
        "CPU replay checks, JSON statistics and figure-generation source. Adapter binaries "
        "and base weights are not bundled. See CITATION.cff for software citation."
    )

    def footer(canvas, doc):
        canvas.setStrokeColor(colors.HexColor("#c7d5dd"))
        canvas.line(42, 35, A4[0] - 42, 35)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#526475"))
        canvas.drawString(42, 23, "LLM Tool-Use Evaluation | local pilot | not a multi-seed study")
        canvas.drawRightString(A4[0] - 42, 23, str(doc.page))

    doc = SimpleDocTemplate(
        str(args.output),
        pagesize=A4,
        leftMargin=42,
        rightMargin=42,
        topMargin=40,
        bottomMargin=45,
        title="LLM Tool-Use Evaluation: local pilot",
        author="Charlie Huo",
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(args.output)


if __name__ == "__main__":
    main()
