"""Common metrics retain failed episodes and explicit undefined denominators."""


def summarize(rows):
    if not rows:
        raise ValueError("no observed episodes; missing runs are not errors")
    keys = [(r["run_id"], r["episode_id"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate episode records")
    n = sum(r["charged_calls"] for r in rows)
    d = sum(r["duplicate_calls"] for r in rows)
    eligible = [r for r in rows if r["budget"] > 0]
    return {
        "episodes": len(rows),
        "accuracy": sum(r["correct"] for r in rows) / len(rows),
        "mean_calls": n / len(rows),
        "mean_duplicates": d / len(rows),
        "redundant_call_rate": d / n if n else None,
        "valid_call_rate": sum(r["valid_calls"] for r in rows) / n if n else None,
        "success_rate": sum(r["successful_calls"] for r in rows) / n if n else None,
        "budget_exhaustion_rate": sum(r["charged_calls"] == r["budget"] for r in eligible)
        / len(eligible)
        if eligible
        else None,
        "denied_attempts": sum(r["denied_calls"] for r in rows),
    }
