"""Whitelisted, pure tools; numeric arguments are bounded decimal strings."""

import re
from decimal import Decimal, localcontext

NUMBER = re.compile(r"[+-]?(?:\d{1,18}(?:\.\d{1,12})?|\.\d{1,12})\Z", re.ASCII)


class ToolError(ValueError):
    """An expected invalid request or execution failure."""


def decimal_value(value):
    if not isinstance(value, str) or not NUMBER.fullmatch(value.strip()):
        raise ToolError("expected bounded decimal string (no exponent, NaN or infinity)")
    return Decimal(value.strip())


def canonical(value):
    number = decimal_value(value)
    if number == 0:
        return "0"
    text = format(number, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def normalize(tool, arguments):
    if not isinstance(arguments, dict):
        raise ToolError("arguments must be an object")
    if tool == "lookup":
        if set(arguments) != {"entity", "field"}:
            raise ToolError("lookup requires exactly entity and field")
        if any(not isinstance(v, str) or not 1 <= len(v.strip()) <= 96 for v in arguments.values()):
            raise ToolError("invalid entity or field")
        return {k: v.strip().casefold() for k, v in arguments.items()}
    if tool == "calculate":
        if set(arguments) != {"op", "a", "b"}:
            raise ToolError("calculate requires exactly op, a, b")
        op = arguments["op"]
        if not isinstance(op, str) or op.strip().lower() not in {"add", "sub", "mul", "div"}:
            raise ToolError("unsupported operation")
        return {
            "op": op.strip().lower(),
            "a": canonical(arguments["a"]),
            "b": canonical(arguments["b"]),
        }
    raise ToolError("unknown tool")


def execute(tool, arguments, world):
    if tool == "lookup":
        try:
            return world[arguments["entity"]][arguments["field"]]
        except KeyError as exc:
            raise ToolError("entity or field not found") from exc
    a, b = Decimal(arguments["a"]), Decimal(arguments["b"])
    with localcontext() as ctx:
        ctx.prec = 64
        op = arguments["op"]
        if op == "div" and b == 0:
            raise ToolError("division by zero")
        value = {
            "add": lambda: a + b,
            "sub": lambda: a - b,
            "mul": lambda: a * b,
            "div": lambda: a / b,
        }[op]()
        return format(value, "f")


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Read one field of a synthetic entity.",
            "parameters": {
                "type": "object",
                "properties": {"entity": {"type": "string"}, "field": {"type": "string"}},
                "required": ["entity", "field"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Perform bounded decimal arithmetic.",
            "parameters": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["add", "sub", "mul", "div"]},
                    "a": {"type": "string"},
                    "b": {"type": "string"},
                },
                "required": ["op", "a", "b"],
                "additionalProperties": False,
            },
        },
    },
]
