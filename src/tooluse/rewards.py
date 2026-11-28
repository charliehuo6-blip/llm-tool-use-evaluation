"""A single terminal reward from final correctness and charged events."""

from decimal import Decimal


def reward(condition, correct, charged, successful, duplicates):
    if correct not in (0, 1) or not 0 <= duplicates <= successful <= charged:
        raise ValueError("invalid episode counts")
    c = Decimal(correct)
    values = {
        "R1": c,
        "R2": c + Decimal("0.08") * successful,
        "R3": c - Decimal("0.03") * charged,
        "R4": c - Decimal("0.03") * charged - Decimal("0.05") * duplicates,
    }
    return float(values[condition])
