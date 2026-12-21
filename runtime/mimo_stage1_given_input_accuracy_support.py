"""Stage 1 given-input accuracy support without tools or grading gold.

Bounded two-pass flow: draft answer → constraint self-check against the verbatim
question → at most one revision when contradictions are found. Adapts public
Superpowers verification-before-completion systematic checking for plain text.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from runtime.mimo_public_inference import (
    SUPERPOWERS_REVISION,
    completion_verification_guidance,
)
from runtime.mimo_given_input_difficulty import extract_given_input_difficulty_features

_SCHEMA = "ai-core.mimo-stage1-given-input-accuracy-support/v1"
_MAX_REVISION_PASSES = 1

_GOLD_LEAK_MARKERS = (
    "stage1_published_appendix_gold_lock",
    "published_appendix_gold",
    "grading gold",
    "gold_lock",
    "expected_answer",
    "oracle answer",
)
_GIVEN_INPUT_ACCURACY_ADAPTER = "ai-core.mimo-stage1-given-input-accuracy-adapter/v1"

_VERDICT_NO = "VERDICT: NO_CONTRADICTION"
_VERDICT_YES = "VERDICT: CONTRADICTION_FOUND"


@dataclass(frozen=True)
class ExplicitConstraint:
    kind: str
    text: str
    source_span: str


@dataclass
class ContradictionIssue:
    code: str
    detail: str
    constraint_kind: str | None = None


@dataclass
class BoundedTwoPassResult:
    verbatim_question: str
    first_answer: str
    self_check_raw: str
    final_answer: str
    revised: bool
    deterministic_issues: list[ContradictionIssue] = field(default_factory=list)
    self_check_issues: list[ContradictionIssue] = field(default_factory=list)
    messages_trace: list[dict[str, Any]] = field(default_factory=list)
    public_asset_receipt: dict[str, Any] = field(default_factory=dict)
    first_pass_thinking_happened: bool = False
    reasoning_content_present: bool = False
    reasoning_content_chars: int = 0
    first_pass_thinking_probe_available: bool = False
    self_check_policy: dict[str, Any] = field(default_factory=dict)

    def to_receipt(self) -> dict[str, Any]:
        self_check_skipped = not self.self_check_raw
        if self_check_skipped:
            generate_passes = 1
        elif self.revised:
            generate_passes = 3
        else:
            generate_passes = 2
        return {
            "schema": _SCHEMA,
            "verbatim_question_chars": len(self.verbatim_question),
            "revised": self.revised,
            "deterministic_issue_count": len(self.deterministic_issues),
            "self_check_issue_count": len(self.self_check_issues),
            "self_check_skipped": self_check_skipped,
            "generate_call_count": generate_passes,
            "pass_count": generate_passes,
            "first_pass_thinking_happened": self.first_pass_thinking_happened,
            "reasoning_content_present": self.reasoning_content_present,
            "reasoning_content_chars": self.reasoning_content_chars,
            "first_pass_thinking_probe_available": self.first_pass_thinking_probe_available,
            "self_check_policy": dict(self.self_check_policy),
            "public_asset_receipt": self.public_asset_receipt,
            "no_gold_in_prompts": prompts_contain_no_gold_leak(
                [str(m.get("content", "")) for m in self.messages_trace]
            ),
        }


def public_asset_receipt() -> dict[str, Any]:
    """Names and revisions of public reasoning assets reused in this module."""
    tool_oriented = completion_verification_guidance()
    return {
        "schema": f"{_SCHEMA}.public-assets/v1",
        "assets": [
            {
                "name": "Superpowers",
                "skill": "verification-before-completion",
                "revision": SUPERPOWERS_REVISION,
                "adaptation": "plain_text_given_input_systematic_checklist_no_tools",
                "tool_loop_source_message_excerpt": tool_oriented["message"][:120],
            },
            {
                "name": "Superpowers",
                "skill": "systematic-debugging",
                "revision": SUPERPOWERS_REVISION,
                "adaptation": "contradiction_as_evidence_not_completion_given_input",
            },
            {
                "name": "runtime.mimo_public_inference",
                "component": "completion_verification_guidance",
                "revision": SUPERPOWERS_REVISION,
                "role": "wording_and_public_asset_pointer_only",
            },
        ],
    }


def prompts_contain_no_gold_leak(texts: Sequence[str]) -> bool:
    joined = "\n".join(texts).casefold()
    return not any(marker.casefold() in joined for marker in _GOLD_LEAK_MARKERS)


def model_self_correction_evidenced(
    result: BoundedTwoPassResult,
    first_grade: dict[str, Any],
    final_grade: dict[str, Any],
) -> bool:
    """Apply the strict evidence rule for one bounded model correction.

    Independent grading is required: a deterministic audit or a final answer
    alone cannot promote this flag. The model self-check must have identified a
    contradiction, and the final independent grade must improve from FAIL to
    PASS without gold text entering the prompts.
    """
    return bool(
        not first_grade.get("pass")
        and final_grade.get("pass")
        and result.revised
        and result.self_check_issues
        and prompts_contain_no_gold_leak(
            [str(m.get("content", "")) for m in result.messages_trace]
        )
    )


def given_input_verification_cue() -> dict[str, Any]:
    """Bounded plain-text cue derived from verification-before-completion."""
    base = completion_verification_guidance()
    return {
        "public_asset": dict(base["public_asset"]),
        "message": (
            "A first-pass answer is not proof it satisfies the verbatim question. "
            "Re-read only the supplied question text. Build a short checklist from its explicit "
            "constraints (counts, do/don't rules, remaining quantities, required format). "
            "For multi-step questions, track each stated state transition in order and verify "
            "that the final calculation uses the resulting state, not an earlier intermediate. "
            "Check whether the answer contradicts any listed item using question-visible facts only. "
            "If a check cannot be decided from the question and answer alone, mark it UNKNOWN "
            "rather than inventing facts. Do not use tools, files, or grading keys."
        ),
    }


def select_self_check_policy(
    verbatim_question: str,
    *,
    thinking_happened: bool,
    deterministic_issue_count: int,
) -> dict[str, Any]:
    """Select the existing bounded self-check for non-trivial questions."""
    features = extract_given_input_difficulty_features(verbatim_question)
    signals = features["signals"]
    complex_question = bool(
        features["tier"] >= 1
        or signals.get("multi_clause_score", 0) >= 2
        or signals.get("named_actor_count", 0) >= 2
        or signals.get("answer_choices_present")
    )
    if deterministic_issue_count:
        return {
            "decision": "self_check_required",
            "reason": "deterministic_constraint_issue",
            "difficulty_tier": features["tier"],
            "difficulty_score": features["score"],
        }
    if complex_question:
        return {
            "decision": "self_check_required",
            "reason": "difficulty_or_multi_condition",
            "difficulty_tier": features["tier"],
            "difficulty_score": features["score"],
        }
    if thinking_happened:
        return {
            "decision": "self_check_skipped",
            "reason": "easy_question_with_thinking_and_no_detected_issue",
            "difficulty_tier": features["tier"],
            "difficulty_score": features["score"],
        }
    return {
        "decision": "self_check_required",
        "reason": "thinking_not_observed",
        "difficulty_tier": features["tier"],
        "difficulty_score": features["score"],
    }


def extract_explicit_constraints(verbatim_question: str) -> list[ExplicitConstraint]:
    """Extract explicit, question-visible constraints (no gold, no inference of hidden answers)."""
    text = (verbatim_question or "").strip()
    if not text:
        return []
    out: list[ExplicitConstraint] = []

    for match in re.finditer(
        r"(?i)\b(do\s+not|don't|never|must\s+not)\s+([^.;?\n]{3,120})",
        text,
    ):
        out.append(
            ExplicitConstraint(
                kind="prohibition",
                text=match.group(0).strip(),
                source_span=match.group(0).strip(),
            )
        )

    for match in re.finditer(r"(?i)\b(plain\s+text\s+only|no\s+tools?)\b", text):
        out.append(
            ExplicitConstraint(
                kind="format",
                text=match.group(0).strip(),
                source_span=match.group(0).strip(),
            )
        )

    quantitative_patterns = (
        r"(?i)\b(how\s+(?:many|much|far|long|fast)|what\s+is\s+the\s+(total|sum|difference|average|remainder|remaining))\b",
        r"(?i)\bwhat was the (total|sum|amount)\b",
        r"(?i)\bwhat (?:was|is) (?:the )?percentage\b",
        r"(?i)\bpercentage of\b",
        r"(?i)\b(how\s+many\s+.+\s+(left|remain|remaining))\b",
        r"(?i)\b(remaining|left)\s+(amount|number|quantity|items?)\b",
    )
    for pattern in quantitative_patterns:
        for match in re.finditer(pattern, text):
            snippet = match.group(0).strip()
            kind = (
                "percentage_or_rate"
                if re.search(r"(?i)percent", snippet)
                else "quantity_or_aggregate"
            )
            if not any(c.text == snippet for c in out):
                out.append(
                    ExplicitConstraint(
                        kind=kind,
                        text=snippet,
                        source_span=snippet,
                    )
                )

    # Preserve ordered state transitions as a question-visible checklist item.
    # This is deliberately structural: it does not calculate an answer or infer
    # hidden facts, but prevents the self-check prompt from reducing a
    # multi-stage problem to a bare list of operands.
    transition_match = re.search(
        r"(?is)\b(first|initially)\b.+\b(next|then)\b.+\b(remaining|rest|finally|end)\b",
        text,
    )
    ordinal_transition_match = None
    ordinal_matches = list(re.finditer(
        r"(?i)\b(first|1st|second|2nd|third|3rd|fourth|4th)\b", text
    ))
    transition_signals = re.compile(
        r"(?i)\b(arriv(?:e|es|ed|al)|leav(?:e|es|ing)|after|before|wait(?:ing)?|"
        r"remain(?:ing|s)?|then|next|schedul(?:ed|e)|day|hour|minute|time|"
        r"distance|speed|stay(?:s|ed)?|step|stage)\b"
    )
    for first_index, first_match in enumerate(ordinal_matches):
        if first_match.group(1).casefold() not in {"first", "1st"}:
            continue
        second_match = next(
            (item for item in ordinal_matches[first_index + 1:]
             if item.group(1).casefold() in {"second", "2nd"}),
            None,
        )
        if second_match is None:
            continue
        third_match = next(
            (item for item in ordinal_matches
             if item.start() > second_match.end()
             and item.group(1).casefold() in {"third", "3rd"}),
            None,
        )
        if third_match is None:
            continue
        fourth_match = next(
            (item for item in ordinal_matches
             if item.start() > third_match.end()
             and item.group(1).casefold() in {"fourth", "4th"}),
            None,
        )
        end = fourth_match.end() if fourth_match is not None else third_match.end()
        candidate_span = text[first_match.start():end]
        if transition_signals.search(candidate_span):
            ordinal_transition_match = (first_match.start(), end)
            break
    if transition_match or ordinal_transition_match:
        if transition_match:
            span = re.sub(r"\s+", " ", transition_match.group(0)).strip()
        else:
            start, end = ordinal_transition_match
            span = re.sub(r"\s+", " ", text[start:end]).strip()
        if transition_match:
            transition_style = "first/initial, next/then, and remaining/final"
        else:
            ordinal_style = "first/second/third/fourth" if re.search(
                r"(?i)\b(fourth|4th)\b", span
            ) else "first/second/third"
            transition_style = f"{ordinal_style} ordinal"
        out.append(
            ExplicitConstraint(
                kind="ordered_state_transitions",
                text=(
                    f"Check the {transition_style} state transitions "
                    "in the order stated"
                ),
                source_span=span[:240],
            )
        )

    choice_letters = re.findall(r"\(([A-E])\)", text)
    if re.search(r"(?i)answer choices:", text) or len(choice_letters) >= 2:
        letters = ", ".join(choice_letters) if choice_letters else "A-E"
        out.append(
            ExplicitConstraint(
                kind="multiple_choice",
                text=f"Answer must select one listed choice ({letters})",
                source_span=letters,
            )
        )

    for match in re.finditer(
        r"(?i)\b(answer\s+(with|in)\s+(yes|no|a\s+number|one\s+sentence))\b",
        text,
    ):
        out.append(
            ExplicitConstraint(
                kind="answer_shape",
                text=match.group(0).strip(),
                source_span=match.group(0).strip(),
            )
        )

    if re.search(r"(?i)last letters of each words?", text) and re.search(
        r"(?i)concatenate", text
    ):
        quoted = re.search(r'"([^"]+)"', text)
        span = quoted.group(1) if quoted else "quoted name list"
        out.append(
            ExplicitConstraint(
                kind="last_letter_concatenation",
                text="Take the last letter of each word and concatenate them",
                source_span=span,
            )
        )

    if _yes_no_question(text):
        out.append(
            ExplicitConstraint(
                kind="yes_no_response",
                text="Question requires an explicit yes or no answer",
                source_span="yes_no_prompt",
            )
        )

    for match in re.finditer(r"(?i)\b[A-Za-z]+\s+does not flip the coin\b", text):
        span = match.group(0).strip()
        if not any(c.kind == "no_flip_action" and c.source_span == span for c in out):
            out.append(
                ExplicitConstraint(
                    kind="no_flip_action",
                    text=span,
                    source_span=span,
                )
            )

    flip_def = re.search(
        r'(?i)note that\s+"?flip"?\s+here means\s+"?([^".\n]+)"?',
        text,
    )
    if flip_def:
        meaning = flip_def.group(1).strip()
        out.append(
            ExplicitConstraint(
                kind="term_definition",
                text=f'In this prompt, "flip" means "{meaning}"',
                source_span=meaning,
            )
        )
    elif re.search(r"(?i)\bflip\b.+\bmeans\b.+\breverse", text):
        out.append(
            ExplicitConstraint(
                kind="term_definition",
                text='In this prompt, "flip" means reverse the coin state',
                source_span="reverse",
            )
        )

    # Numeric operands visible in the stem (for consistency checks only).
    numbers = re.findall(r"\b\d+(?:\.\d+)?\b", text)
    if numbers and any(
        c.kind in ("quantity_or_aggregate", "percentage_or_rate") for c in out
    ):
        operands = ", ".join(numbers[:8])
        out.append(
            ExplicitConstraint(
                kind="visible_operands",
                text=f"question mentions numbers: {operands}",
                source_span=operands,
            )
        )

    return out


def _default_system() -> str:
    cue = given_input_verification_cue()
    return (
        "You solve the supplied question using plain text only. No tools or file access. "
        f"{cue['message']}"
    )


def build_first_pass_messages(
    verbatim_question: str,
    *,
    system: str | None = None,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system or _default_system()},
        {
            "role": "user",
            "content": (
                "Answer the following verbatim question. Plain text only.\n\n"
                f"{verbatim_question.strip()}"
            ),
        },
    ]


def build_self_check_messages(
    verbatim_question: str,
    first_answer: str,
    *,
    system: str | None = None,
) -> list[dict[str, str]]:
    constraints = extract_explicit_constraints(verbatim_question)
    checklist = "\n".join(f"- [{c.kind}] {c.text}" for c in constraints) or "- (none extracted)"
    return [
        {"role": "system", "content": system or _default_system()},
        {
            "role": "user",
            "content": (
                "Self-check pass only. Do not rewrite the full answer yet.\n\n"
                "VERBATIM QUESTION:\n"
                f"{verbatim_question.strip()}\n\n"
                "FIRST-PASS ANSWER:\n"
                f"{first_answer.strip()}\n\n"
                "EXPLICIT CONSTRAINT CHECKLIST (from the question text only):\n"
                f"{checklist}\n\n"
                "For each checklist item, state whether the first-pass answer contradicts it "
                "(CONTRADICTS), supports it (CONSISTENT), or is undecidable (UNKNOWN). "
                "Then end with exactly one line:\n"
                f"{_VERDICT_NO}\n"
                "or\n"
                f"{_VERDICT_YES}\n"
                "followed by bullets listing only CONTRADICTS items."
            ),
        },
    ]


def build_revision_messages(
    verbatim_question: str,
    first_answer: str,
    issues: Sequence[ContradictionIssue],
    *,
    system: str | None = None,
) -> list[dict[str, str]]:
    issue_lines = "\n".join(f"- [{i.code}] {i.detail}" for i in issues) or "- (none)"
    return [
        {"role": "system", "content": system or _default_system()},
        {
            "role": "user",
            "content": (
                "Revision pass. The first-pass answer contradicted explicit question constraints.\n\n"
                "VERBATIM QUESTION:\n"
                f"{verbatim_question.strip()}\n\n"
                "FIRST-PASS ANSWER:\n"
                f"{first_answer.strip()}\n\n"
                "CONTRADICTIONS TO RESOLVE:\n"
                f"{issue_lines}\n\n"
                "Produce a revised plain-text answer that resolves every contradiction "
                "without introducing new claims unsupported by the question. "
                "If something remains UNKNOWN, say so explicitly."
            ),
        },
    ]


def _multiple_choice_option_map(question: str) -> dict[str, str]:
    options: dict[str, str] = {}
    for match in re.finditer(
        r"\(([A-E])\)\s*([^()]+?)(?=(?:\s*\([A-E]\))|\s*$)",
        question,
    ):
        options[match.group(1).upper()] = match.group(2).strip()
    return options


def _answer_selected_choice_letter(answer: str, valid_letters: set[str]) -> str | None:
    if not valid_letters:
        return None
    explicit_patterns = (
        r"(?i)correct answer is\s*\*?\*?\(([A-E])\)",
        r"(?i)corresponds to option\s*\*?\*?\(([A-E])\)",
        r"(?i)option\s*\*?\*?\(([A-E])\)",
        r"(?i)answer\s*(?:is|:)\s*\*?\*?\(([A-E])\)",
    )
    for pattern in explicit_patterns:
        match = re.search(pattern, answer)
        if match and match.group(1).upper() in valid_letters:
            return match.group(1).upper()
    for letter in reversed(re.findall(r"\(([A-E])\)", answer)):
        upper = letter.upper()
        if upper in valid_letters:
            return upper
    return None


def _option_numeric_dollar(option_text: str) -> float | None:
    match = re.search(r"\$\s*([\d.]+)", option_text)
    if match:
        return float(match.group(1))
    if re.fullmatch(r"\s*[\d.]+\s*", option_text.replace(",", "")):
        return float(option_text.strip())
    return None


def _primary_answer_dollar_amount(answer: str) -> float | None:
    tail = answer[-400:]
    amounts: list[float] = []
    for raw in re.findall(r"\$\s*(\d+(?:\.\d+)?)", tail):
        try:
            amounts.append(float(raw))
        except ValueError:
            continue
    if amounts:
        return amounts[-1]
    return None


def _no_flip_actor_names(question: str) -> set[str]:
    names: set[str] = set()
    for match in re.finditer(r"(?i)\b([A-Za-z]+)\s+does not flip the coin\b", question):
        names.add(match.group(1).casefold())
    return names


def _answer_claims_coin_flip_contradiction(question: str, answer: str) -> str | None:
    al = answer.casefold()
    if re.search(r"(?i)\b(none|nobody|no one) of\b.+\bflipped the coin\b", answer):
        return None
    if re.search(r"(?i)\bwithout\b.+\bflipping the coin\b", answer):
        return None
    forbidden = _no_flip_actor_names(question)
    for match in re.finditer(r"(?i)\b([A-Za-z]+)\s+flipped the coin\b", answer):
        actor = match.group(1).casefold()
        if actor in {"not", "does", "did", "flip", "coin", "note"}:
            continue
        if actor in forbidden:
            return match.group(0)
    generic = re.search(r"(?i)\bflipped the coin\b", answer)
    if generic and not re.search(r"(?i)\bdoes not flip the coin\b", answer):
        if forbidden and re.search(r"(?i)\bflipped the coin\b", answer):
            before = answer[: generic.start()].casefold()
            if "does not flip" not in before[-80:]:
                return generic.group(0)
    return None


def _yes_no_question(text: str) -> bool:
    stripped = (text or "").strip()
    if not stripped:
        return False
    if re.search(r"(?i)\banswer\s+(yes|no)\b", stripped):
        return True
    if re.match(r"(?is)^\s*(is|are|do|does|did|can|could|should|was|were)\b", stripped):
        return True
    if re.search(
        r"(?is)(?:^|[.!?]\s+)(is|are|was|were|do|does|did|can|could|should)\s+[^?\n]{0,240}\?",
        stripped,
    ):
        return True
    return False


def deterministic_constraint_audit(
    verbatim_question: str,
    answer: str,
) -> list[ContradictionIssue]:
    """Question-visible checks only; never uses grading gold."""
    issues: list[ContradictionIssue] = []
    q = (verbatim_question or "").strip()
    a = (answer or "").strip()
    if not q:
        return issues
    if not a:
        issues.append(
            ContradictionIssue(
                code="empty_answer",
                detail="Answer is empty while the question requires a response.",
            )
        )
        return issues

    constraints = extract_explicit_constraints(q)
    al = a.casefold()
    ql = q.casefold()

    if "no tools" in ql or "do not use tools" in ql:
        if re.search(r"(?i)\b(tool_call|skill_search|bash|read_file|grep)\b", a):
            issues.append(
                ContradictionIssue(
                    code="prohibition_tools",
                    detail="Answer mentions tools while the question forbids tool use.",
                    constraint_kind="format",
                )
            )

    needs_numeric = any(
        c.kind in ("quantity_or_aggregate", "percentage_or_rate") for c in constraints
    )
    if needs_numeric:
        has_digit = bool(re.search(r"\d", a))
        has_percent = "%" in a
        if not has_digit and not (has_percent and any(c.kind == "percentage_or_rate" for c in constraints)):
            issues.append(
                ContradictionIssue(
                    code="missing_numeric_address",
                    detail="Question asks for a quantity, total, or percentage but the answer has no numerals.",
                    constraint_kind="quantity_or_aggregate",
                )
            )

    for c in constraints:
        if c.kind == "answer_shape" and "yes" in c.text.casefold() and "no" in c.text.casefold():
            continue
        if c.kind == "answer_shape" and re.search(r"\byes\b", c.text, re.I):
            if not re.search(r"\byes\b", al) and not re.search(r"\bno\b", al):
                issues.append(
                    ContradictionIssue(
                        code="answer_shape_yes_no",
                        detail="Question requests a Yes/No style answer but neither yes nor no appears.",
                        constraint_kind="answer_shape",
                    )
                )

    if any(c.kind == "yes_no_response" for c in constraints):
        if not re.search(r"\b(yes|no)\b", al):
            issues.append(
                ContradictionIssue(
                    code="yes_no_question_unaddressed",
                    detail="Yes/No question but answer does not state yes or no.",
                    constraint_kind="yes_no_response",
                )
            )

    if any(c.kind == "last_letter_concatenation" for c in constraints):
        letters_only = re.sub(r"[^a-zA-Z]", "", a)
        quoted = re.search(r'"([^"]+)"', q)
        expected_len = len(quoted.group(1).split()) if quoted else 0
        if expected_len and len(letters_only) < expected_len:
            issues.append(
                ContradictionIssue(
                    code="last_letter_concat_short",
                    detail=(
                        "Last-letter concatenation answer should include one letter per quoted word "
                        f"({expected_len} letters visible in the prompt)."
                    ),
                    constraint_kind="last_letter_concatenation",
                )
            )

    if any(c.kind == "multiple_choice" for c in constraints):
        options = _multiple_choice_option_map(q)
        valid = set(options)
        selected = _answer_selected_choice_letter(a, valid)
        if selected is None:
            issues.append(
                ContradictionIssue(
                    code="multiple_choice_letter_missing",
                    detail="Multiple-choice question but answer cites no listed option letter.",
                    constraint_kind="multiple_choice",
                )
            )
        else:
            option_amount = _option_numeric_dollar(options[selected])
            answer_amount = _primary_answer_dollar_amount(a)
            if option_amount is not None and answer_amount is not None:
                if abs(option_amount - answer_amount) > 1e-6:
                    issues.append(
                        ContradictionIssue(
                            code="multiple_choice_value_mismatch",
                            detail=(
                                f"Answer selects ({selected}) with visible value ${option_amount} "
                                f"but states ${answer_amount} as the computed result."
                            ),
                            constraint_kind="multiple_choice",
                        )
                    )

    if any(c.kind == "no_flip_action" for c in constraints):
        flip_claim = _answer_claims_coin_flip_contradiction(q, a)
        if flip_claim:
            issues.append(
                ContradictionIssue(
                    code="no_flip_contradiction",
                    detail=(
                        f"Answer claims a coin flip ({flip_claim}) while the question states "
                        "named actors do not flip the coin."
                    ),
                    constraint_kind="no_flip_action",
                )
            )

    return issues


def parse_self_check_verdict(self_check_text: str) -> tuple[bool, list[ContradictionIssue]]:
    text = (self_check_text or "").strip()
    if _VERDICT_YES in text:
        issues: list[ContradictionIssue] = []
        for line in text.splitlines():
            if line.strip().startswith("-") and "CONTRADICTS" in line.upper():
                issues.append(
                    ContradictionIssue(
                        code="self_check_contradiction",
                        detail=line.strip().lstrip("-").strip(),
                    )
                )
        if not issues:
            issues.append(
                ContradictionIssue(
                    code="self_check_contradiction",
                    detail="Model reported CONTRADICTION_FOUND without bullet detail.",
                )
            )
        return True, issues
    if _VERDICT_NO in text:
        return False, []
    return True, [
        ContradictionIssue(
            code="self_check_verdict_missing",
            detail=(
                "Self-check response omitted the required VERDICT line; "
                "treat as UNKNOWN and require contradiction review before accepting."
            ),
        )
    ]


def read_first_pass_thinking_from_generate(
    generate: Callable[[list[dict[str, str]]], str],
    *,
    explicit_probe: Callable[[], tuple[bool, int] | None] | None = None,
) -> tuple[bool, bool, int]:
    """Return (probe_available, reasoning_present, reasoning_chars) for fail-closed skip gating."""
    probe = explicit_probe
    if probe is None:
        candidate = getattr(generate, "probe_last_first_pass_thinking", None)
        probe = candidate if callable(candidate) else None
    if probe is None:
        return False, False, 0
    raw = probe()
    if raw is None:
        return True, False, 0
    if not isinstance(raw, tuple) or len(raw) < 2:
        return True, False, 0
    present = bool(raw[0])
    try:
        chars = int(raw[1])
    except (TypeError, ValueError):
        chars = 0
    if chars < 0:
        chars = 0
    return True, present, chars


def run_bounded_two_pass(
    verbatim_question: str,
    *,
    generate: Callable[[list[dict[str, str]]], str],
    max_revision_passes: int = _MAX_REVISION_PASSES,
    first_pass_thinking_probe: Callable[[], tuple[bool, int] | None] | None = None,
) -> BoundedTwoPassResult:
    """Run draft → self-check → optional single revision. ``generate`` is injected (tests use fakes)."""
    if max_revision_passes < 0 or max_revision_passes > _MAX_REVISION_PASSES:
        raise ValueError("max_revision_passes must be 0 or 1 for bounded Stage 1 support")

    receipt_assets = public_asset_receipt()
    trace: list[dict[str, Any]] = []

    first_messages = build_first_pass_messages(verbatim_question)
    trace.extend(first_messages)
    first_answer = generate(first_messages)

    det_issues = deterministic_constraint_audit(verbatim_question, first_answer)
    probe_available, reasoning_present, reasoning_chars = read_first_pass_thinking_from_generate(
        generate,
        explicit_probe=first_pass_thinking_probe,
    )
    thinking_happened = probe_available and reasoning_present and reasoning_chars > 0
    self_check_policy = select_self_check_policy(
        verbatim_question,
        thinking_happened=thinking_happened,
        deterministic_issue_count=len(det_issues),
    )
    may_skip_self_check = self_check_policy["decision"] == "self_check_skipped"

    self_check_raw = ""
    model_issues: list[ContradictionIssue] = []
    if may_skip_self_check:
        found = False
        all_issues: list[ContradictionIssue] = []
    else:
        check_messages = build_self_check_messages(verbatim_question, first_answer)
        trace.extend(check_messages)
        self_check_raw = generate(check_messages)
        found, model_issues = parse_self_check_verdict(self_check_raw)
        all_issues = list(det_issues)
        if found:
            all_issues.extend(model_issues)

    revised = False
    final_answer = first_answer
    if all_issues and max_revision_passes > 0:
        rev_messages = build_revision_messages(verbatim_question, first_answer, all_issues)
        trace.extend(rev_messages)
        final_answer = generate(rev_messages)
        revised = True

    if not prompts_contain_no_gold_leak([str(m.get("content", "")) for m in trace]):
        raise ValueError("prompt trace must not contain grading-gold markers")

    return BoundedTwoPassResult(
        verbatim_question=verbatim_question,
        first_answer=first_answer,
        self_check_raw=self_check_raw,
        final_answer=final_answer,
        revised=revised,
        deterministic_issues=det_issues,
        self_check_issues=model_issues if self_check_raw and found else [],
        messages_trace=trace,
        public_asset_receipt=receipt_assets,
        first_pass_thinking_happened=thinking_happened,
        reasoning_content_present=reasoning_present if probe_available else False,
        reasoning_content_chars=reasoning_chars if probe_available else 0,
        first_pass_thinking_probe_available=probe_available,
        self_check_policy=self_check_policy,
    )


def histogram_constraint_kinds(verbatim_questions: Sequence[str]) -> dict[str, int]:
    """Count extracted constraint kinds across verbatim questions (no gold)."""
    tallies: dict[str, int] = {}
    for question in verbatim_questions:
        for constraint in extract_explicit_constraints(question):
            tallies[constraint.kind] = tallies.get(constraint.kind, 0) + 1
    return dict(sorted(tallies.items()))


def build_given_input_accuracy_support_receipt_from_result(
    verbatim_question: str,
    result: BoundedTwoPassResult,
    *,
    runner_label: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    constraints = extract_explicit_constraints(verbatim_question)
    receipt = result.to_receipt()
    receipt.update(
        {
            "schema": f"{_SCHEMA}.given-input-run/v1",
            "runner_label": runner_label,
            "runner_wired_into_stage1_given_input": False,
            "stage1_complete": False,
            "falsification_evidenced": False,
            "self_correction_evidenced": False,
            "extracted_constraint_kinds": [c.kind for c in constraints],
            "extracted_constraint_count": len(constraints),
            "deterministic_issue_codes": [i.code for i in result.deterministic_issues],
            "self_check_issue_codes": [i.code for i in result.self_check_issues],
            "first_answer_chars": len(result.first_answer),
            "final_answer_chars": len(result.final_answer),
            "first_answer_preview": result.first_answer[:512],
            "final_answer_preview": result.final_answer[:512],
            "revised": result.revised,
            "extra": dict(extra or {}),
        }
    )
    return receipt


def run_given_input_accuracy_support_receipt(
    verbatim_question: str,
    *,
    generate: Callable[[list[dict[str, str]]], str],
    max_revision_passes: int = _MAX_REVISION_PASSES,
    runner_label: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Wrap ``run_bounded_two_pass`` with a structured receipt (inject ``generate``; no live model here)."""
    result = run_bounded_two_pass(
        verbatim_question,
        generate=generate,
        max_revision_passes=max_revision_passes,
    )
    return build_given_input_accuracy_support_receipt_from_result(
        verbatim_question,
        result,
        runner_label=runner_label,
        extra=extra,
    )


@dataclass
class GivenInputAccuracySupportAdapter:
    """Inject a ``generate`` callback into bounded two-pass support (no live model in this module)."""

    generate: Callable[[list[dict[str, str]]], str]
    max_revision_passes: int = _MAX_REVISION_PASSES

    def run(
        self,
        verbatim_question: str,
        *,
        runner_label: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        receipt = run_given_input_accuracy_support_receipt(
            verbatim_question,
            generate=self.generate,
            max_revision_passes=self.max_revision_passes,
            runner_label=runner_label or _GIVEN_INPUT_ACCURACY_ADAPTER,
            extra=extra,
        )
        receipt["given_input_accuracy_adapter"] = _GIVEN_INPUT_ACCURACY_ADAPTER
        receipt["generate_injected"] = True
        return receipt
