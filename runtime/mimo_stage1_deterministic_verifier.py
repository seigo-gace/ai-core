"""Question-visible deterministic checks for Stage 1 reasoning support.

Only relationships that can be derived from literal question text are checked
here. Meaning selection, ambiguous interpretation, and solution strategy remain
MiMo responsibilities. The implementation uses Python's standard-library
``Decimal`` arithmetic; it does not add a solver, loop, database, or tool.
"""
from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any


def _percentages(text: str) -> list[Decimal]:
    values: list[Decimal] = []
    for match in re.finditer(r"(?i)\b(\d+(?:\.\d+)?)\s*%", text or ""):
        try:
            values.append(Decimal(match.group(1)))
        except InvalidOperation:
            continue
    return values


def _last_answer_percentage(answer: str) -> Decimal | None:
    matches = list(re.finditer(r"(?i)(-?\d+(?:\.\d+)?)\s*%", answer or ""))
    if not matches:
        return None
    try:
        return Decimal(matches[-1].group(1))
    except InvalidOperation:
        return None


def verify_question_visible_numeric_constraints(
    question: str,
    answer: str,
) -> list[dict[str, Any]]:
    """Return generic findings for literal percentage-chain inconsistencies.

    The pattern is deliberately structural: two visible percentages, a
    percentage of ``the remaining``, and a ``rest`` result. It does not use a
    gold answer or a task identifier and does not infer a hidden interpretation.
    """
    text = question or ""
    if not re.search(r"(?i)\bof\s+the\s+remaining\b", text):
        return []
    if not re.search(r"(?i)\b(?:the\s+)?rest\b|\bremaining\b", text):
        return []
    percentages = _percentages(text)
    if len(percentages) < 2 or not all(Decimal(0) <= value <= Decimal(100) for value in percentages[:2]):
        return []
    answer_percentage = _last_answer_percentage(answer)
    if answer_percentage is None:
        return []
    first, second = percentages[:2]
    expected = (Decimal(100) - first) * (Decimal(100) - second) / Decimal(100)
    if expected == answer_percentage:
        return []
    return [
        {
            "code": "percentage_chain_value_mismatch",
            "detail": (
                "Question-visible percentage chain leaves "
                f"{expected.normalize():g}% for the rest, but the answer's final visible "
                f"percentage is {answer_percentage.normalize():g}%."
            ),
            "constraint_kind": "percentage_or_rate",
            "basis": "literal_question_percentages_and_remaining_rest_structure",
        }
    ]
