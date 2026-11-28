"""Per-request accounting and immutable episode worlds, independent of trainers."""

import copy
import json

from tooluse.rewards import reward
from tooluse.scoring import score
from tooluse.tools import TOOL_SCHEMAS, ToolError, execute, normalize


class Episode:
    def __init__(self, task, budget, *, run_id="local", episode_id="0", group_id=None):
        if type(budget) is not int or budget < 0:
            raise ValueError("budget must be a nonnegative integer")
        self._task = copy.deepcopy(task)
        self._world = copy.deepcopy(task["world"])
        self.budget = budget
        self.run_id, self.episode_id, self.group_id = run_id, episode_id, group_id
        self.events = []
        self._success_keys = set()
        self.finished = False
        self.final_answer = None
        self.termination_reason = None

    @property
    def charged_calls(self):
        return sum(e["charged"] for e in self.events)

    @property
    def remaining(self):
        return self.budget - self.charged_calls

    def model_input(self):
        # Deliberate allowlist: never pass the dataset row directly to a model.
        return {
            "question": self._task["question"],
            "budget": self.budget,
            "tools": copy.deepcopy(TOOL_SCHEMAS),
            "answer_protocol": 'Return {"final_answer": "value"}; no prose in value.',
        }

    def _event(
        self,
        tool,
        arguments,
        status,
        *,
        charged=False,
        normalized=None,
        result=None,
        duplicate=False,
        valid=False,
        denial_reason=None,
    ):
        before = self.remaining
        event = {
            "run_id": self.run_id,
            "episode_id": self.episode_id,
            "group_id": self.group_id,
            "task_id": self._task["task_id"],
            "event_index": len(self.events),
            "tool": tool,
            "arguments": copy.deepcopy(arguments),
            "normalized_arguments": normalized,
            "status": status,
            "result": result,
            "charged": charged,
            "valid": valid,
            "duplicate": duplicate,
            "budget_before": before,
            "budget_after": before - int(charged),
            "denial_reason": denial_reason,
        }
        self.events.append(event)
        # Only the tool response, never event annotations or ground truth, goes to the model.
        return {
            "status": status,
            "result": copy.deepcopy(result),
            "remaining_budget": self.remaining,
        }

    def call(self, tool, arguments, *, final_only=False):
        if self.finished:
            raise RuntimeError("episode already terminated")
        if final_only or self.remaining == 0:
            reason = "budget_exhausted" if self.remaining == 0 else "final_only"
            return self._event(tool, arguments, "denied", denial_reason=reason)
        try:
            normalized = normalize(tool, arguments)
        except ToolError as exc:
            return self._event(tool, arguments, "invalid", charged=True, result=str(exc))
        try:
            result = execute(tool, normalized, self._world)
        except ToolError as exc:
            return self._event(
                tool,
                arguments,
                "failed",
                charged=True,
                valid=True,
                normalized=normalized,
                result=str(exc),
            )
        key = json.dumps([tool, normalized], sort_keys=True)
        duplicate = key in self._success_keys
        self._success_keys.add(key)
        return self._event(
            tool,
            arguments,
            "success",
            charged=True,
            valid=True,
            normalized=normalized,
            result=result,
            duplicate=duplicate,
        )

    def parse_error(self, raw):
        if self.finished:
            raise RuntimeError("episode already terminated")
        return self._event(None, {"raw": raw}, "parse_error")

    def finish(self, answer=None, reason="final_answer"):
        if self.finished:
            raise RuntimeError("episode already terminated")
        self.final_answer = answer
        self.termination_reason = reason
        self.finished = True

    def summary(self):
        if not self.finished:
            raise RuntimeError("cannot score an unfinished episode")
        n = self.charged_calls
        v = sum(e["status"] == "success" for e in self.events)
        d = sum(e["duplicate"] for e in self.events)
        c = score(self.final_answer, self._task)
        return {
            "run_id": self.run_id,
            "episode_id": self.episode_id,
            "group_id": self.group_id,
            "task_id": self._task["task_id"],
            "split": self._task["split"],
            "family_id": self._task["family_id"],
            "template_id": self._task["template_id"],
            "budget": self.budget,
            "final_answer": self.final_answer,
            "correct": c,
            "termination_reason": self.termination_reason,
            "charged_calls": n,
            "successful_calls": v,
            "duplicate_calls": d,
            "valid_calls": sum(e["valid"] for e in self.events),
            "denied_calls": sum(e["status"] == "denied" for e in self.events),
            "parse_errors": sum(e["status"] == "parse_error" for e in self.events),
            "rewards": {r: reward(r, c, n, v, d) for r in ("R1", "R2", "R3", "R4")},
        }
