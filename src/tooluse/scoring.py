"""Only an explicit final-answer field is scored; never scan transcript numbers."""

from decimal import Decimal, localcontext

from tooluse.tools import ToolError, decimal_value


def score(answer, task):
    if not isinstance(answer, str) or len(answer) > 256:
        return 0
    if task["answer_type"] == "text":
        return int(
            " ".join(answer.split()).casefold() == " ".join(task["ground_truth"].split()).casefold()
        )
    try:
        actual, expected = decimal_value(answer), decimal_value(task["ground_truth"])
    except ToolError:
        return 0
    with localcontext() as ctx:
        ctx.prec = 64
        return int(abs(actual - expected) <= Decimal(task.get("tolerance", "0")))
