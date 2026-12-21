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


_NEGATION_WORDS = frozenset({"not", "never", "no", "nobody", "none", "without"})
_CONDITIONAL_WORDS = frozenset({"if", "unless", "would", "could", "might", "possibly", "maybe"})


def _normalise_action_verb(verb: str) -> str:
    value = verb.casefold()
    for suffix in ("ing", "ed", "es", "s"):
        if value.endswith(suffix) and len(value) > len(suffix) + 2:
            return value[: -len(suffix)]
    return value


def verify_question_visible_action_constraints(
    question: str,
    answer: str,
) -> list[dict[str, Any]]:
    """Check direct question-visible negative action constraints generically.

    This is deliberately limited to literal subject/verb/object statements. It
    never resolves conditionals or ambiguous prose; those findings are returned
    as ``UNKNOWN`` so the model remains responsible for meaning. It replaces
    task-specific action handlers (for example a coin-only exception).
    """
    text = question or ""
    response = answer or ""
    negative_pattern = re.compile(
        r"(?i)\b(?P<subject>[A-Za-z][A-Za-z0-9_-]*|no\s+one|nobody|none)\s+"
        r"(?:(?:does|did|will|can|should)\s+)?not\s+"
        r"(?P<verb>[A-Za-z]+)(?:\s+(?P<object>[^.;?!\n]+))?"
    )
    findings: list[dict[str, Any]] = []
    for match in negative_pattern.finditer(text):
        subject = re.sub(r"\s+", " ", match.group("subject")).casefold()
        verb = _normalise_action_verb(match.group("verb"))
        object_text = (match.group("object") or "").strip()
        verb_forms = {verb, f"{verb}s", f"{verb}es", f"{verb}ed", f"{verb}d", f"{verb}ing"}
        if verb and verb[-1] not in "aeiouy":
            verb_forms.update({f"{verb}{verb[-1]}ed", f"{verb}{verb[-1]}ing"})
        verb_pattern = "(?:" + "|".join(sorted((re.escape(item) for item in verb_forms), key=len, reverse=True)) + ")"
        action_pattern = re.compile(
            rf"(?i)\b{verb_pattern}\b"
            rf"(?:\s+{re.escape(object_text)})?"
            if object_text
            else rf"(?i)\b{verb_pattern}\b"
        )
        for claim in action_pattern.finditer(response):
            window = response[max(0, claim.start() - 80):claim.end() + 40].casefold()
            sentence = response[max(0, response.rfind(".", 0, claim.start()) + 1):
                                response.find(".", claim.end()) if response.find(".", claim.end()) >= 0 else len(response)]
            sentence_lower = sentence.casefold()
            if any(word in sentence_lower.split() for word in _CONDITIONAL_WORDS):
                findings.append({
                    "status": "UNKNOWN",
                    "code": "conditional_action_claim",
                    "detail": "Action claim is conditional or hypothetical; no contradiction asserted.",
                    "subject": subject,
                    "action": f"{verb} {object_text}".strip(),
                })
                continue
            if any(re.search(rf"\b{re.escape(word)}\b", window) for word in _NEGATION_WORDS):
                continue
            if subject not in {"no one", "nobody", "none"} and not re.search(
                rf"(?i)\b{re.escape(subject)}\b", response[:claim.end()]
            ):
                continue
            findings.append({
                "status": "CONTRADICTION",
                "code": "negated_action_contradiction",
                "detail": (
                    f"Question states that {subject} does not perform "
                    f"{verb} {object_text}, but the answer asserts that action."
                ).strip(),
                "subject": subject,
                "action": f"{verb} {object_text}".strip(),
            })
            break
    return findings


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
    """Return findings through the generic numeric verifier interface.

    The currently implemented pattern is deliberately structural: two visible
    percentages, a percentage of ``the remaining``, and a ``rest`` result. It
    does not use a gold answer or a task identifier and does not infer a hidden
    interpretation. Other numeric/unit/order cases must be added as generic
    verifier cases, not as task-specific handlers.
    """
    text = question or ""
    if not re.search(r"(?i)\bof\s+the\s+remaining\b", text):
        return []
    if not re.search(r"(?i)\b(?:the\s+)?(?:rest|remaining|left)\b", text):
        return []
    if re.search(r"(?i)\btotal\s+(?:amount\s+)?spent\b", text):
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
