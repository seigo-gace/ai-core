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
        r"(?:(?P<aux>does|did|will|can|should)\s+not\s+|"
        r"(?P<contract>doesn't|didn't|won't|can't|shouldn't)\s+)"
        r"(?P<verb>[A-Za-z]+)(?:\s+(?P<object>[^,.;?!\n]+))?"
    )
    findings: list[dict[str, Any]] = []
    for match in negative_pattern.finditer(text):
        subject = re.sub(r"\s+", " ", match.group("subject")).casefold()
        verb = _normalise_action_verb(match.group("verb"))
        object_text = (match.group("object") or "").strip()
        sentence_start = max(text.rfind(".", 0, match.start()), text.rfind("?", 0, match.start()), text.rfind("!", 0, match.start())) + 1
        question_sentence = text[sentence_start: text.find(".", match.end()) if text.find(".", match.end()) >= 0 else len(text)]
        # A conditional premise is not a literal prohibition.  Leave it for
        # semantic reasoning instead of turning the hypothetical into a fact.
        if re.match(r"(?is)^\s*(if|unless|when|whenever)\b", question_sentence):
            findings.append({
                "status": "UNKNOWN",
                "code": "conditional_action_claim",
                "detail": "Action constraint occurs in a conditional or hypothetical premise.",
                "subject": subject,
                "action": f"{verb} {object_text}".strip(),
            })
            continue
        verb_forms = {verb, f"{verb}s", f"{verb}es", f"{verb}ed", f"{verb}d", f"{verb}ing"}
        if verb and verb[-1] not in "aeiouy":
            verb_forms.update({f"{verb}{verb[-1]}ed", f"{verb}{verb[-1]}ing"})
        verb_pattern = "(?:" + "|".join(sorted((re.escape(item) for item in verb_forms), key=len, reverse=True)) + ")"
        subject_pattern = rf"\b{re.escape(subject)}\b"
        action_pattern = re.compile(
            rf"(?i){subject_pattern}\s+(?:(?:does|did|will|can|should)\s+)?"
            rf"(?P<verb>{verb_pattern})\b"
            rf"(?:\s+{re.escape(object_text)})"
            if object_text
            else rf"(?i){subject_pattern}\s+(?:(?:does|did|will|can|should)\s+)?{verb_pattern}\b"
        )
        broad_action_pattern = re.compile(
            rf"(?i){subject_pattern}\s+(?:(?:does|did|will|can|should)\s+)?"
            rf"{verb_pattern}\b(?:\s+(?P<response_object>[^,.;?!\n]+))?"
        )
        exact_match = False
        for claim in action_pattern.finditer(response):
            sentence_start = max(response.rfind(".", 0, claim.start()), response.rfind("?", 0, claim.start()), response.rfind("!", 0, claim.start())) + 1
            sentence_end_candidates = [p for p in (response.find(".", claim.end()), response.find("?", claim.end()), response.find("!", claim.end())) if p >= 0]
            sentence = response[sentence_start:(min(sentence_end_candidates) if sentence_end_candidates else len(response))]
            sentence_lower = sentence.casefold()
            if re.search(r"(?i)\b(if|unless|when|whenever|would|could|might|possibly|maybe)\b", sentence_lower):
                findings.append({
                    "status": "UNKNOWN",
                    "code": "conditional_action_claim",
                    "detail": "Action claim is conditional or hypothetical; no contradiction asserted.",
                    "subject": subject,
                    "action": f"{verb} {object_text}".strip(),
                })
                continue
            if re.search(r"(?i)\bnone\s+of\b", sentence_lower) and re.search(
                rf"(?i)\b{re.escape(subject)}\b", sentence_lower
            ):
                # "None of Summer ..." is a collective negation, not an
                # affirmative action by Summer.
                continue
            # The subject-specific pattern above prevents unrelated negations
            # (for example, 'Alice did not complain') from suppressing or
            # creating a finding for Walter's action.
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
            exact_match = True
            break
        if object_text and not exact_match:
            for claim in broad_action_pattern.finditer(response):
                response_object = re.sub(
                    r"\s+", " ", (claim.group("response_object") or "").strip()
                ).casefold()
                if response_object and response_object != object_text.casefold():
                    findings.append({
                        "status": "UNKNOWN",
                        "code": "object_scope_unsupported",
                        "detail": "The answer has the same subject and action but a different or unsupported object.",
                        "subject": subject,
                        "action": verb,
                        "question_object": object_text,
                        "response_object": response_object,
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
    # This verifier proves one specific two-stage chain.  A longer chain needs
    # a different complete derivation; applying only the first two would turn
    # an unsupported structure into a false contradiction.
    if len(percentages) != 2 or not all(Decimal(0) <= value <= Decimal(100) for value in percentages):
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
