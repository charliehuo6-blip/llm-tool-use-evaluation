import copy
import json
import tempfile
import unittest
from pathlib import Path

from tooluse.demo import oracle_episode
from tooluse.environment import Episode
from tooluse.generate_data import generate, make_bank, validate, write_bank
from tooluse.metrics import summarize
from tooluse.rewards import reward
from tooluse.rollout import Generation, run
from tooluse.scoring import score
from tooluse.tools import ToolError, execute, normalize


def lookup_task():
    return list(generate("validation", 2))[1]


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.task = lookup_task()
        self.args = self.task["oracle_lookups"][0]

    def test_zero_budget_denies_without_charge_and_allows_answer(self):
        env = Episode(self.task, 0)
        self.assertEqual(env.call("lookup", self.args)["status"], "denied")
        env.finish(self.task["ground_truth"])
        self.assertEqual(env.summary()["correct"], 1)
        self.assertEqual(env.summary()["charged_calls"], 0)
        self.assertEqual(env.summary()["denied_calls"], 1)

    def test_budget_one_with_multiple_requests(self):
        env = Episode(self.task, 1)
        statuses = [env.call("lookup", self.args)["status"] for _ in range(3)]
        self.assertEqual(statuses, ["success", "denied", "denied"])
        self.assertEqual(env.remaining, 0)

    def test_failures_are_charged_but_not_duplicates(self):
        env = Episode(self.task, 8)
        env.call("unknown", {})
        env.call("lookup", {})
        env.call("lookup", {"entity": "missing", "field": "rate"})
        for _ in range(2):
            env.call("calculate", {"op": "div", "a": "1", "b": "0"})
        env.finish()
        s = env.summary()
        self.assertEqual(
            (
                s["charged_calls"],
                s["valid_calls"],
                s["successful_calls"],
                s["duplicate_calls"],
                s["correct"],
            ),
            (5, 3, 0, 0, 0),
        )

    def test_normalized_duplicate_lookup(self):
        env = Episode(self.task, 8)
        env.call("lookup", self.args)
        env.call("lookup", {k: " " + v.upper() + " " for k, v in self.args.items()})
        env.finish()
        self.assertEqual(env.summary()["duplicate_calls"], 1)

    def test_normalized_duplicate_calculation(self):
        env = Episode(self.task, 8)
        env.call("calculate", {"op": "add", "a": "01.00", "b": "-0"})
        env.call("calculate", {"op": " ADD ", "a": "1", "b": "0.0"})
        env.call("calculate", {"op": "add", "a": "0", "b": "1"})
        env.finish()
        self.assertEqual(env.summary()["duplicate_calls"], 1)

    def test_isolation_and_no_world_mutation(self):
        original = copy.deepcopy(self.task)
        a, b = Episode(self.task, 8), Episode(self.task, 8)
        a.call("lookup", self.args)
        b.call("lookup", self.args)
        self.assertFalse(b.events[0]["duplicate"])
        self.task["world"][self.args["entity"]]["rate"] = "999"
        self.assertEqual(a.call("lookup", self.args)["result"], original["ground_truth"])

    def test_model_input_allowlist(self):
        env = Episode(self.task, 8)
        prompt = env.model_input()
        self.assertEqual(set(prompt), {"question", "budget", "tools", "answer_protocol"})
        for forbidden in ("ground_truth", "oracle_lookups", "world", "operands"):
            self.assertNotIn(forbidden, prompt)
        prompt["tools"].clear()
        self.assertEqual(len(env.model_input()["tools"]), 2)

    def test_terminal_state(self):
        env = Episode(self.task, 1)
        with self.assertRaises(RuntimeError):
            env.summary()
        env.finish()
        with self.assertRaises(RuntimeError):
            env.call("lookup", self.args)

    def test_budget_validation(self):
        for k in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                Episode(self.task, k)


class ToolsAndScoringTests(unittest.TestCase):
    def test_arithmetic(self):
        for op, expected in (("add", "0.3"), ("sub", "-0.1"), ("mul", "0.02"), ("div", "0.5")):
            args = normalize("calculate", {"op": op, "a": "0.1", "b": "0.2"})
            self.assertEqual(execute("calculate", args, {}), expected)

    def test_numeric_rejection(self):
        for number in (
            True,
            1,
            1.5,
            "nan",
            "Infinity",
            "1e99",
            "9" * 100,
            "__import__('os')",
            "١",
            "",
        ):
            with self.assertRaises(ToolError):
                normalize("calculate", {"op": "add", "a": number, "b": "1"})

    def test_no_extra_keys(self):
        with self.assertRaises(ToolError):
            normalize("lookup", {"entity": "a", "field": "x", "path": "secret"})

    def test_strict_final_scoring(self):
        task = {"answer_type": "decimal", "ground_truth": "12.5", "tolerance": "0"}
        for answer in ("The answer is 12.5", "12.5 then 7", None, "NaN", "12.5001"):
            self.assertEqual(score(answer, task), 0)
        self.assertEqual(score("12.500", task), 1)
        self.assertEqual(score(" YES ", {"answer_type": "text", "ground_truth": "yes"}), 1)

    def test_rewards_from_specification(self):
        self.assertEqual(
            [reward(r, 1, 8, 8, 7) for r in ("R1", "R2", "R3", "R4")], [1, 1.64, 0.76, 0.41]
        )
        self.assertEqual(reward("R4", 0, 8, 8, 7), -0.59)

    def test_reward_correctness_dominance_at_training_budget(self):
        for r in ("R1", "R2", "R3", "R4"):
            correct, wrong = [], []
            for n in range(9):
                for v in range(n + 1):
                    for d in range(max(v, 1)):
                        correct.append(reward(r, 1, n, v, d))
                        wrong.append(reward(r, 0, n, v, d))
            self.assertGreater(min(correct), max(wrong))


class DatasetTests(unittest.TestCase):
    def test_hand_examples_for_every_template(self):
        for split in ("train", "test_ood", "adversarial"):
            for task in generate(split, 30):
                base = task["base_family"]
                if base == "A":
                    task["operands"] = ["17", "12"]
                    expected = "17"
                elif base == "C":
                    task["operands"] = ["3", "2.25"]
                    expected = "6.75"
                else:
                    entity = task["oracle_lookups"][0]["entity"]
                    task["world"][entity] = {"rate": "7.25", "hours": "4"}
                    expected = "7.25" if base == "B" else "29.00"
                task["ground_truth"] = expected
                self.assertEqual(oracle_episode(task).summary()["final_answer"], expected)

    def test_formal_sized_development_fixture(self):
        # A fixture seed, not a frozen research test set or model evaluation.
        tasks = make_bank("formal", seed=17)
        self.assertEqual(len(tasks), 5600)
        for task in tasks:
            self.assertEqual(oracle_episode(task).summary()["correct"], 1)

    def test_id_ood_matched_difficulty_and_family(self):
        from collections import Counter

        tasks = make_bank()
        id_counts = Counter(
            (t["family_id"], t["difficulty"]) for t in tasks if t["split"] == "test_id"
        )
        ood_counts = Counter(
            (t["family_id"], t["difficulty"]) for t in tasks if t["split"] == "test_ood"
        )
        self.assertEqual(id_counts, ood_counts)

    def test_near_duplicate_numeric_questions_rejected(self):
        task = next(generate("train", 1))
        other = copy.deepcopy(task)
        other.update(task_id="other", world_id="other", question="Different phrasing")
        with self.assertRaises(ValueError):
            validate([task, other])

    def test_deterministic_pilot_and_independent_oracle(self):
        tasks = make_bank()
        self.assertEqual(tasks, make_bank())
        self.assertEqual(len(tasks), 432)
        for task in tasks:
            self.assertEqual(oracle_episode(task).summary()["correct"], 1)
            self.assertEqual(oracle_episode(task).charged_calls, task["oracle_min_lookups"])

    def test_split_templates_and_worlds(self):
        tasks = make_bank()
        validate(tasks)
        train_templates = {t["template_id"] for t in tasks if t["split"] == "train"}
        ood_templates = {t["template_id"] for t in tasks if t["split"] == "test_ood"}
        self.assertFalse(train_templates & ood_templates)
        with self.assertRaises(ValueError):
            validate(tasks + [tasks[0]])

    def test_manifest_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            self.assertEqual(write_bank(a), write_bank(b))
            for file in a.iterdir():
                self.assertEqual(file.read_bytes(), (b / file.name).read_bytes())
            with self.assertRaises(FileExistsError):
                write_bank(a)

    def test_hand_computed_examples(self):
        for task in generate("train", 50):
            if task["base_family"] == "B":
                task["world"][task["oracle_lookups"][0]["entity"]]["rate"] = "7.25"
                task["ground_truth"] = "7.25"
                self.assertEqual(oracle_episode(task).summary()["final_answer"], "7.25")
            elif task["base_family"] == "C":
                task["operands"], task["ground_truth"] = ["3", "2.25"], "6.75"
                self.assertEqual(oracle_episode(task).summary()["final_answer"], "6.75")


class RolloutTests(unittest.TestCase):
    def test_context_overflow_is_observed_failure(self):
        def policy(*args, **kwargs):
            return Generation('{"final_answer":"7"}', 1, 5000)

        result, _, _ = run(lookup_task(), 8, policy)
        self.assertEqual(result["termination_reason"], "context_limit")
        self.assertEqual(result["correct"], 0)

    def test_adapter_cannot_exceed_token_allowance(self):
        def policy(*args, **kwargs):
            return Generation("invalid", kwargs["max_new_tokens"] + 1, 10)

        with self.assertRaises(ValueError):
            run(lookup_task(), 8, policy)

    def test_parallel_requests_and_final_opportunity(self):
        task = lookup_task()
        seen = []

        def policy(messages, *, final_only, max_new_tokens):
            seen.append(final_only)
            if final_only:
                payload = {"final_answer": task["ground_truth"]}
            else:
                payload = {
                    "tool_calls": [{"name": "lookup", "arguments": task["oracle_lookups"][0]}] * 3
                }
            return Generation(json.dumps(payload), 10, 100)

        result, events, _ = run(task, 1, policy)
        self.assertEqual(seen, [False, True])
        self.assertEqual(result["charged_calls"], 1)
        self.assertEqual(result["denied_calls"], 2)
        self.assertEqual(result["correct"], 1)
        self.assertEqual([e["budget_after"] for e in events], [0, 0, 0])

    def test_malformed_output_terminates(self):
        def bad(*args, **kwargs):
            return Generation("not json", 1, 5)

        result, _, _ = run(lookup_task(), 8, bad, max_turns=2)
        self.assertEqual(result["parse_errors"], 3)
        self.assertEqual(result["correct"], 0)
        self.assertEqual(result["charged_calls"], 0)

    def test_reserved_token_budget(self):
        seen = []

        def policy(messages, *, final_only, max_new_tokens):
            seen.append((final_only, max_new_tokens))
            return Generation("not json", max_new_tokens, 5)

        result, _, _ = run(lookup_task(), 8, policy, max_generated_tokens=100, final_reserve=20)
        self.assertEqual(seen, [(False, 80), (True, 20)])
        self.assertEqual(result["model_generated_tokens"], 100)

    def test_budget_zero_never_executes(self):
        def policy(*args, **kwargs):
            return Generation(
                json.dumps({"tool_calls": [{"name": "lookup", "arguments": {}}]}), 10, 5
            )

        result, _, _ = run(lookup_task(), 0, policy)
        self.assertEqual(result["charged_calls"], 0)
        self.assertEqual(result["denied_calls"], 1)

    def test_metrics_keep_failures_and_na(self):
        task = list(generate("validation", 1))[0]
        a = oracle_episode(task, 0, episode_id="a").summary()
        b = Episode(task, 0, episode_id="b")
        b.finish()
        metrics = summarize([a, b.summary()])
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertIsNone(metrics["redundant_call_rate"])
        self.assertIsNone(metrics["budget_exhaustion_rate"])
        with self.assertRaises(ValueError):
            summarize([a, a])


if __name__ == "__main__":
    unittest.main()
