"""Stage 1 given-input accuracy support without tools or grading gold.

Bounded two-pass flow: draft answer → constraint self-check against the verbatim
question → at most one revision when contradictions are found. Adapts public
Superpowers verification-before-completion systematic checking for plain text.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

# The existing constraint/difficulty/audit functions are also imported by the
# stdlib-only Model Gate. They must not load the experimental gold-lock,
# checkpoint I/O, or optional mimoagent/filelock dependency at import time.
# Keep the established checkpoint helpers for the compound experiment below.
if __package__:
    from runtime.mimo_public_inference import (
        SUPERPOWERS_REVISION,
        completion_verification_guidance,
    )
    from runtime.mimo_given_input_difficulty import (
        extract_given_input_difficulty_features,
        plan_given_input_thinking_budget,
        reallocate_given_input_thinking_budget,
    )
    from runtime.mimo_stage1_deterministic_verifier import (
        verify_question_visible_action_constraints,
        verify_question_visible_numeric_constraints,
    )
else:
    from mimo_public_inference import (  # type: ignore[no-redef]
        SUPERPOWERS_REVISION,
        completion_verification_guidance,
    )
    from mimo_given_input_difficulty import (  # type: ignore[no-redef]
        extract_given_input_difficulty_features,
        plan_given_input_thinking_budget,
        reallocate_given_input_thinking_budget,
    )
    from mimo_stage1_deterministic_verifier import (  # type: ignore[no-redef]
        verify_question_visible_action_constraints,
        verify_question_visible_numeric_constraints,
    )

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
    critique_found: bool = False
    critique_step_count: int = 0
    verification_question_count: int = 0
    verification_failure_count: int = 0
    verification_unknown_count: int = 0
    verification_malformed_count: int = 0
    local_repair_requested: bool = False
    condition_relation_count: int = 0
    condition_integrity_check_enabled: bool = False
    cove_independent_used: bool = False
    cove_independent_status: str = "NOT_RUN"
    cove_independent_output_chars: int = 0
    cove_independent_disagreement: bool = False
    generate_call_count: int = 0
    constraint_verification_states: list[dict[str, Any]] = field(default_factory=list)
    compound_reasoning_support_plan: dict[str, Any] = field(default_factory=dict)

    def equipment_lifecycle(self) -> dict[str, dict[str, Any]]:
        """Record selection through adoption without claiming unmeasured effect."""
        active = set(self.compound_reasoning_support_plan.get("active_components", []))
        selected = lambda name: name in active

        def entry(name: str, *, connected: str, executed: str) -> dict[str, Any]:
            return {
                "selection": {
                    "status": "SELECTED" if selected(name) else "NOT_SELECTED",
                    "basis": "compound_reasoning_support_plan",
                },
                "connection": {"status": connected},
                "execution": {"status": executed},
                "effect": {
                    "status": "UNKNOWN",
                    "basis": "component_effect_not_isolated_in_this_run",
                },
                "adoption": {
                    "status": "NOT_ADOPTED",
                    "basis": "requires_nonregressing_independent_evidence",
                },
            }

        return {
            "difficulty_planner": entry(
                "difficulty_planner", connected="AVAILABLE", executed="EXECUTED"
            ),
            "question_visible_deterministic_audit": entry(
                "question_visible_deterministic_audit",
                connected="AVAILABLE",
                executed="EXECUTED" if self.deterministic_issues or self.first_answer else "NOT_EXECUTED",
            ),
            "condition_dependency_integrity": entry(
                "condition_dependency_integrity",
                connected="AVAILABLE",
                executed=(
                    "EXECUTED"
                    if self.condition_relation_count
                    else "NO_APPLICABLE_RELATION"
                ),
            ),
            "self_refine_critique": entry(
                "self_refine_critique",
                connected="AVAILABLE",
                executed="EXECUTED" if self.critique_found else "NOT_EXECUTED",
            ),
            "cove_bounded_verification": entry(
                "cove_bounded_verification",
                connected="AVAILABLE",
                executed=(
                    "EXECUTED"
                    if self.verification_question_count or self.cove_independent_used
                    else "NOT_EXECUTED"
                ),
            ),
            "self_debug_local_repair": entry(
                "self_debug_local_repair",
                connected="AVAILABLE",
                executed="EXECUTED" if self.local_repair_requested else "NOT_EXECUTED",
            ),
            "dynamic_budget": entry(
                "dynamic_budget", connected="PLANNER_ONLY", executed="PLANNED"
            ),
            "context_kv": entry(
                "context_kv", connected="REQUESTED_ONLY", executed="PLANNED"
            ),
            "checkpoint_continuation": entry(
                "checkpoint_continuation", connected="AVAILABLE", executed="PLANNED"
            ),
        }

    def to_receipt(self) -> dict[str, Any]:
        self_check_skipped = not self.self_check_raw
        generate_passes = self.generate_call_count or 1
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
            "reasoning_support_method": {
                "critique": "Self-Refine_adapted",
                "verification_questions": "CoVe_adapted_bounded_to_three",
                "local_repair": "Self-Debug_adapted_single_revision",
                "new_loop": False,
            },
            "critique_found": self.critique_found,
            "critique_step_count": self.critique_step_count,
            "verification_question_count": self.verification_question_count,
            "verification_failure_count": self.verification_failure_count,
            "verification_unknown_count": self.verification_unknown_count,
            "verification_malformed_count": self.verification_malformed_count,
            "local_repair_requested": self.local_repair_requested,
            "reasoning_support_observation": {
                "critique_records_observed": self.critique_step_count,
                "verification_records_observed": self.verification_question_count,
                "verification_failures_observed": self.verification_failure_count,
                "verification_unknowns_observed": self.verification_unknown_count,
                "verification_malformed_records_observed": self.verification_malformed_count,
            },
            "context_retention_policy": {
                "question_preserved_verbatim": True,
                "unresolved_issues_forwarded_to_revision": True,
                "new_storage_or_loop": False,
            },
            "condition_integration_observation": {
                "relation_count": self.condition_relation_count,
                "integrity_check_enabled": self.condition_integrity_check_enabled,
            },
            "constraint_verification_states": [dict(item) for item in self.constraint_verification_states],
            "cove_independence": {
                "used": self.cove_independent_used,
                "status": self.cove_independent_status,
                "output_chars": self.cove_independent_output_chars,
            "raw_output_persisted": False,
            "raw_output_forwarded_to_trace": False,
                "answer_signature_disagreement": self.cove_independent_disagreement,
            },
            "compound_reasoning_support_plan": dict(self.compound_reasoning_support_plan),
            "equipment_lifecycle": self.equipment_lifecycle(),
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
            {
                "name": "Self-Refine",
                "source": "https://github.com/madaan/self-refine",
                "license": "Apache-2.0",
                "reuse_decision": "ADAPT_ALGORITHM_ONLY",
                "implementation_status": "IMPLEMENTED_MINIMAL_ADAPTATION",
                "adaptation": "specific_critique_then_single_refine_in_existing_bounded_two_pass",
            },
            {
                "name": "Chain-of-Verification",
                "source": "https://arxiv.org/abs/2309.11495",
                "license": "paper_reference_not_vendored",
                "reuse_decision": "ADAPT_ALGORITHM_ONLY",
                "implementation_status": "IMPLEMENTED_MINIMAL_ADAPTATION",
                "adaptation": "up_to_three_question_answer_status_checks_in_existing_self_check_call",
            },
            {
                "name": "Self-Debug",
                "source": "public_self_debug_method_pattern",
                "license": "not_vendored",
                "reuse_decision": "ADAPT_ALGORITHM_ONLY",
                "implementation_status": "IMPLEMENTED_MINIMAL_ADAPTATION",
                "adaptation": "repair_only_criticized_step_in_existing_single_revision_call",
            },
            {
                "name": "Python standard library",
                "component": "Decimal and regular-expression parsing",
                "reuse_decision": "DIRECT_USE",
                "implementation_status": "IMPLEMENTED",
                "adaptation": "question_visible_numeric_constraint_verification_without_gold_or_task_id",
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
    diagnostics = parse_self_check_diagnostics(result.self_check_raw)
    return bool(
        not first_grade.get("pass")
        and final_grade.get("pass")
        and result.revised
        and result.self_check_issues
        and diagnostics["critique_found"]
        and (
            diagnostics["verification_failure_count"] > 0
            or diagnostics["local_repair_requested"]
        )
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
            "rather than inventing facts. Do not use tools, files, or grading keys. "
            "When a contradiction is possible, identify the exact step or claim and why it fails; "
            "do not merely say the answer is wrong."
        ),
    }


def select_self_check_policy(
    verbatim_question: str,
    *,
    thinking_happened: bool,
    deterministic_issue_count: int,
    independent_cove: bool = False,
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
    if independent_cove:
        return {
            "decision": "self_check_required",
            "reason": "independent_cove_requested",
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
    deterministic_issues: Sequence[ContradictionIssue] | None = None,
    condition_relations: Sequence[dict[str, Any]] | None = None,
    independent_verification: str | None = None,
    constraint_states: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, str]]:
    # The verifier's indices refer to the canonical constraint list, not
    # overlapping raw extractor spans.  A mismatched/stale index must never
    # remove a different unresolved condition from the model's checklist.
    constraints = canonicalize_explicit_constraints(
        extract_explicit_constraints(verbatim_question)
    )
    verified_for_reduction = {
        state["constraint_index"]
        for state in (constraint_states or [])
        if isinstance(state, Mapping)
        and state.get("status") == "VERIFIED"
        and state.get("reasoning_reduction_eligible") is True
        and state.get("verification_class") == "deterministic_solution"
        and type(state.get("constraint_index")) is int
        and 0 <= state["constraint_index"] < len(constraints)
        and state.get("kind") == constraints[state["constraint_index"]].kind
        and state.get("source_span") == constraints[state["constraint_index"]].source_span
    }
    remaining_constraints = [
        constraint
        for index, constraint in enumerate(constraints)
        if index not in verified_for_reduction
    ]
    checklist = (
        "\n".join(f"- [{c.kind}] {c.text}" for c in remaining_constraints)
        if remaining_constraints
        else "- (all mechanically verified constraints omitted; inspect semantic and adversarial risks)"
    )
    audit = deterministic_issues or []
    audit_text = "\n".join(f"- [{item.code}] {item.detail}" for item in audit) or "- (none)"
    relation_text = "\n".join(
        f"- {relation['label']}"
        for relation in (condition_relations or [])
    ) or "- (none extracted)"
    independent_text = (independent_verification or "").strip()
    independent_block = (
        "INDEPENDENT VERIFICATION OUTPUT (generated without seeing the first-pass answer):\n"
        f"{independent_text[:1600]}\n\n"
        "Use it only as a separate check; do not assume it is correct.\n\n"
        if independent_text
        else ""
    )
    return [
        {"role": "system", "content": system or _default_system()},
        {
            "role": "user",
            "content": (
                "Self-check pass only. Do not rewrite the full answer yet.\n\n"
                "VERBATIM QUESTION:\n"
                f"{verbatim_question}\n\n"
                "FIRST-PASS ANSWER:\n"
                f"{first_answer}\n\n"
                f"{independent_block}"
                "EXPLICIT CONSTRAINT CHECKLIST (from the question text only):\n"
                f"{checklist}\n\n"
                "QUESTION-VISIBLE AUDIT OBSERVATIONS (not an answer key):\n"
                f"{audit_text}\n\n"
                "CONDITION DEPENDENCY CHECKLIST (question-visible structure):\n"
                f"{relation_text}\n"
                "Verify that each dependent condition is applied in order and that the final "
                "answer uses the terminal state rather than an earlier intermediate.\n\n"
                "ADVERSARIAL CRITIQUE (Self-Refine adaptation):\n"
                "If any step or claim is wrong, write one concise line per issue as "
                "CRITIQUE[n] STEP=<step or claim>; WHY=<question-visible reason>; "
                "IMPACT=<affected result>. When the audit observations are non-empty, "
                "a complete CRITIQUE record is mandatory even if the first answer is empty. "
                "If no issue exists, write CRITIQUE: NONE.\n\n"
                "FINITE VERIFICATION QUESTIONS (CoVe adaptation, maximum 3):\n"
                "Ask only questions needed to test a high-risk constraint. Use exactly these fields "
                "when used: VERIFY_Q[n]: ..., VERIFY_A[n]: ..., "
                "VERIFY_STATUS[n]=PASS|FAIL|UNKNOWN. Do not invent facts.\n\n"
                "For each checklist item, state whether the first-pass answer contradicts it "
                "(CONTRADICTS), supports it (CONSISTENT), or is undecidable (UNKNOWN). "
                "Then write LOCAL_REPAIR: <step numbers to repair> or LOCAL_REPAIR: NONE. "
                "This is a critique, not a rewritten answer.\n\n"
                "Then end with exactly one line:\n"
                f"{_VERDICT_NO}\n"
                "or\n"
                f"{_VERDICT_YES}\n"
                "followed by bullets listing only CONTRADICTS items."
            ),
        },
    ]


def build_independent_cove_messages(verbatim_question: str) -> list[dict[str, str]]:
    """Ask for a bounded independent solution before exposing the draft.

    The output is kept in memory and only structured status/length is recorded;
    hidden reasoning is never persisted. This is a bounded CoVe separation, not
    a second agent loop.
    """
    return [
        {"role": "system", "content": _default_system()},
        {
            "role": "user",
            "content": (
                "Independent verification pass. Do not inspect or assume any draft answer.\n\n"
                "Solve the following verbatim question independently and concisely. Return only:\n"
                "INDEPENDENT_ANSWER: <short answer>\n"
                "INDEPENDENT_STATUS: PASS\n\n"
                f"VERBATIM QUESTION:\n{verbatim_question}"
            ),
        },
    ]


def parse_independent_cove_response(text: str) -> tuple[str, str] | None:
    """Parse exactly the requested independent answer/status pair in memory."""
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if len(lines) != 2:
        return None
    answer = re.fullmatch(r"(?i)INDEPENDENT_ANSWER\s*:\s*(\S.*)", lines[0])
    status = re.fullmatch(r"(?i)INDEPENDENT_STATUS\s*:\s*(PASS|FAIL|UNKNOWN)", lines[1])
    return (answer.group(1).strip(), status.group(1).upper()) if answer and status else None


def parse_independent_cove_status(text: str) -> str:
    parsed = parse_independent_cove_response(text)
    return parsed[1] if parsed else "UNKNOWN"


def _cove_answer_signature(question: str, answer: str) -> tuple[str, str] | None:
    """Extract only explicit, machine-comparable answer forms.

    This is a disagreement signal, not a correctness oracle.  Free-form
    semantic answers stay with MiMo; only choice letters, yes/no, and explicit
    percentages are compared.
    """
    text = (answer or "").strip()
    if not text:
        return None
    options = _multiple_choice_option_map(question)
    if options:
        match = re.search(
            r"(?i)(?:independent_answer|correct\s+answer|answer|option|choice)\s*(?:is|:)?\s*\*?\(?([A-E])\)?",
            text,
        )
        if match and match.group(1).upper() in options:
            return ("choice", match.group(1).upper())
    if _yes_no_question(question):
        match = re.match(r"(?is)^\s*(yes|no)(?=\s|[.!?,;:]|$)", text)
        if match:
            return ("yes_no", match.group(1).casefold())
    matches = re.findall(r"(-?\d+(?:\.\d+)?)\s*%", text)
    if matches:
        return ("percentage", matches[-1])
    return None


def cove_independent_answer_disagrees(
    question: str,
    first_answer: str,
    independent_output: str,
) -> bool:
    parsed = parse_independent_cove_response(independent_output)
    if parsed is None:
        return False
    independent_answer = parsed[0]
    first_signature = _cove_answer_signature(question, first_answer)
    independent_signature = _cove_answer_signature(question, independent_answer)
    return bool(
        first_signature
        and independent_signature
        and first_signature[0] == independent_signature[0]
        and first_signature[1] != independent_signature[1]
    )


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
                f"{verbatim_question}\n\n"
                "FIRST-PASS ANSWER:\n"
                f"{first_answer}\n\n"
                "CONTRADICTIONS TO RESOLVE:\n"
                f"{issue_lines}\n\n"
                "LOCAL REPAIR (Self-Debug adaptation): repair only the criticized step(s), "
                "preserve unaffected calculations and constraints, and do not regenerate an "
                "unrelated solution.\n\n"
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

    for finding in verify_question_visible_numeric_constraints(q, a):
        issues.append(
            ContradictionIssue(
                code=str(finding["code"]),
                detail=str(finding["detail"]),
                constraint_kind=str(finding.get("constraint_kind"))
                if finding.get("constraint_kind") else None,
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

    for finding in verify_question_visible_action_constraints(q, a):
        if finding.get("status") == "CONTRADICTION":
            issues.append(
                ContradictionIssue(
                    code="no_flip_contradiction",
                    detail=str(finding.get("detail") or "Question-visible action contradiction."),
                    constraint_kind="action_constraint",
                )
            )

    return issues


def canonicalize_explicit_constraints(
    constraints: Sequence[ExplicitConstraint],
) -> list[ExplicitConstraint]:
    """Collapse overlapping same-kind extractor spans for condition accounting.

    The extractor intentionally exposes several useful patterns, but budget
    accounting must not count ``How many`` and ``How many days are left`` as
    two independent conditions. Keep the more specific span and preserve
    order; this is bookkeeping only and does not infer a solution.
    """
    canonical: list[ExplicitConstraint] = []
    for candidate in constraints:
        replaced = False
        for index, existing in enumerate(canonical):
            if existing.kind != candidate.kind:
                continue
            existing_span = existing.source_span.casefold()
            candidate_span = candidate.source_span.casefold()
            if existing_span in candidate_span:
                canonical[index] = candidate
                replaced = True
                break
            if candidate_span in existing_span:
                replaced = True
                break
        if not replaced:
            canonical.append(candidate)
    return canonical


def classify_constraint_verification_states(
    verbatim_question: str,
    answer: str,
    issues: Sequence[ContradictionIssue] | None = None,
) -> list[dict[str, Any]]:
    """Classify visible constraints without treating silence as verification.

    The deterministic verifier only emits a contradiction when it can prove
    one.  Absence of such a finding is therefore ``UNVERIFIED`` (or
    ``UNKNOWN`` when an intentionally unsupported semantic form is present),
    never ``VERIFIED``.  This keeps the model responsible for meaning and
    prevents budget reduction from a false negative.
    """
    constraints = canonicalize_explicit_constraints(
        extract_explicit_constraints(verbatim_question)
    )
    issue_list = list(issues or deterministic_constraint_audit(verbatim_question, answer))
    action_findings = verify_question_visible_action_constraints(verbatim_question, answer)
    positive_evidence = _deterministic_positive_constraint_evidence(
        verbatim_question,
        answer,
        issue_list,
    )
    unknown_kinds = {
        str(item.get("constraint_kind") or "")
        for item in action_findings
        if item.get("status") == "UNKNOWN"
    }
    kind_counts: dict[str, int] = {}
    for constraint in constraints:
        kind_counts[constraint.kind] = kind_counts.get(constraint.kind, 0) + 1
    states: list[dict[str, Any]] = []
    for index, constraint in enumerate(constraints):
        key = (constraint.kind, constraint.source_span)
        related = [
            item for item in issue_list
            if item.constraint_kind == constraint.kind
            or (
                item.constraint_kind == "action_constraint"
                and constraint.kind == "no_flip_action"
            )
        ]
        if related:
            # A kind-only issue cannot safely identify one of several
            # same-kind constraints.  Preserve the uncertainty instead of
            # spreading one finding across unrelated conditions.
            if kind_counts.get(constraint.kind, 0) > 1:
                status = "UNKNOWN"
                basis = "constraint_kind_ambiguous_for_deterministic_finding"
            else:
                status = "CONTRADICTION"
                basis = "deterministic_verifier_finding"
        elif constraint.kind in unknown_kinds:
            status = "UNKNOWN"
            basis = "deterministic_verifier_declined_semantic_judgment"
        elif key in positive_evidence and kind_counts.get(constraint.kind, 0) == 1:
            evidence = positive_evidence[key]
            status = "VERIFIED"
            basis = evidence["basis"]
            verification_class = evidence["verification_class"]
            reasoning_reduction_eligible = bool(
                evidence["reasoning_reduction_eligible"]
            )
        else:
            status = "UNVERIFIED"
            basis = "no_positive_verification_evidence"
        if related:
            verification_class = "deterministic_contradiction"
            reasoning_reduction_eligible = False
        elif constraint.kind in unknown_kinds:
            verification_class = "semantic_unknown"
            reasoning_reduction_eligible = False
        elif key not in positive_evidence or kind_counts.get(constraint.kind, 0) != 1:
            verification_class = "unverified"
            reasoning_reduction_eligible = False
        states.append({
            "constraint_index": index,
            "kind": constraint.kind,
            "source_span": constraint.source_span,
            "status": status,
            "basis": basis,
            "verification_class": verification_class,
            "reasoning_reduction_eligible": reasoning_reduction_eligible,
        })
    return states


def _deterministic_positive_constraint_evidence(
    verbatim_question: str,
    answer: str,
    issues: Sequence[ContradictionIssue],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Return only positive, question-visible evidence safe for budget use.

    A missing contradiction is not evidence.  This helper is intentionally
    narrow: it marks response-shape constraints and the two deterministic
    calculations already implemented by the verifier, but never claims that a
    semantic, ordered, or quantity answer is correct.
    """
    constraints = canonicalize_explicit_constraints(
        extract_explicit_constraints(verbatim_question)
    )
    answer_text = (answer or "").strip()
    evidence: dict[tuple[str, str], dict[str, Any]] = {}
    issue_kinds = {item.constraint_kind for item in issues if item.constraint_kind}

    def add(
        kind: str,
        basis: str,
        *,
        verification_class: str,
        reasoning_reduction_eligible: bool,
    ) -> None:
        matches = [item for item in constraints if item.kind == kind]
        if len(matches) == 1 and kind not in issue_kinds:
            evidence[(matches[0].kind, matches[0].source_span)] = {
                "basis": basis,
                "verification_class": verification_class,
                "reasoning_reduction_eligible": reasoning_reduction_eligible,
            }

    # A yes/no response is verified only when exactly one explicit response is
    # present; explanatory prose or both values remain unverified.
    if any(item.kind == "yes_no_response" for item in constraints):
        response_match = re.match(
            r"(?is)^\s*(yes|no)(?=\s|[.!?,;:]|$)", answer_text
        )
        if response_match:
            add(
                "yes_no_response",
                "deterministic_exact_yes_no_response_shape",
                verification_class="format",
                reasoning_reduction_eligible=False,
            )

    # Multiple-choice verification is limited to the explicit contract that a
    # listed choice was selected.  It is not a claim that the selected choice
    # is the semantically correct answer.
    if any(item.kind == "multiple_choice" for item in constraints):
        options = _multiple_choice_option_map(verbatim_question)
        selected = _answer_selected_choice_letter(answer_text, set(options))
        if selected is not None:
            add(
                "multiple_choice",
                "deterministic_listed_choice_selection",
                verification_class="format",
                reasoning_reduction_eligible=False,
            )

    # The exact last-letter result is fully derivable from the quoted words;
    # length alone is deliberately insufficient.
    if any(item.kind == "last_letter_concatenation" for item in constraints):
        quoted = re.search(r'"([^"]+)"', verbatim_question)
        expected = "".join(word[-1] for word in quoted.group(1).split()) if quoted else ""
        letters_only = re.sub(r"[^a-zA-Z]", "", answer_text).casefold()
        if expected and letters_only == expected.casefold():
            add(
                "last_letter_concatenation",
                "deterministic_exact_last_letter_result",
                verification_class="deterministic_solution",
                reasoning_reduction_eligible=True,
            )

    # Reuse the existing generic percentage-chain verifier's supported
    # structure, but require an exact calculated result before marking it
    # VERIFIED.  Unsupported numeric problems remain UNVERIFIED.
    if any(item.kind == "percentage_or_rate" for item in constraints):
        question = verbatim_question or ""
        if (
            re.search(r"(?i)\bof\s+the\s+remaining\b", question)
            and re.search(r"(?i)\b(?:the\s+)?(?:rest|remaining|left)\b", question)
            and not re.search(r"(?i)\btotal\s+(?:amount\s+)?spent\b", question)
        ):
            percentages = [
                value for value in re.findall(r"(?i)\b(\d+(?:\.\d+)?)\s*%", question)
            ]
            answer_percentages = re.findall(r"(?i)(-?\d+(?:\.\d+)?)\s*%", answer_text)
            # The existing verifier supports exactly one two-stage chain.  Do
            # not treat the first two percentages as a proof for a longer
            # chain; an unsupported chain remains the model's responsibility.
            if len(percentages) == 2 and answer_percentages:
                from decimal import Decimal, InvalidOperation
                try:
                    first, second = (Decimal(value) for value in percentages[:2])
                    expected = (Decimal(100) - first) * (Decimal(100) - second) / Decimal(100)
                    if expected == Decimal(answer_percentages[-1]):
                        add(
                            "percentage_or_rate",
                            "deterministic_exact_percentage_chain",
                            verification_class="deterministic_solution",
                            reasoning_reduction_eligible=True,
                        )
                except InvalidOperation:
                    pass
    return evidence


def verified_constraint_count(states: Sequence[Mapping[str, Any]]) -> int:
    """Count only VERIFIED states that safely remove reasoning work.

    Format compliance remains observable as ``VERIFIED`` but is not a solved
    semantic/calculation constraint and therefore never reduces the next
    reasoning budget.
    """
    return sum(
        1
        for state in states
        if state.get("status") == "VERIFIED"
        and state.get("reasoning_reduction_eligible") is True
    )


def parse_self_check_verdict(self_check_text: str) -> tuple[bool, list[ContradictionIssue]]:
    text = (self_check_text or "").strip()
    # The model is instructed to return one verdict line. Prose quotations,
    # duplicate markers or competing verdicts are not a verified clean check.
    verdicts = re.findall(
        r"(?im)^[ \t]*VERDICT[ \t]*:[ \t]*(.*)$", text
    )
    if len(verdicts) == 1 and verdicts[0].strip().upper() == "CONTRADICTION_FOUND":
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
    if len(verdicts) == 1 and verdicts[0].strip().upper() == "NO_CONTRADICTION":
        return False, []
    return True, [
        ContradictionIssue(
            code="self_check_verdict_missing",
            detail=(
                "Self-check response omitted or made the required VERDICT line ambiguous; "
                "treat as UNKNOWN and require contradiction review before accepting."
            ),
        )
    ]


def parse_self_check_diagnostics(self_check_text: str) -> dict[str, Any]:
    """Parse bounded, visible critique metadata without storing hidden reasoning."""
    text = self_check_text or ""
    critique_matches = re.findall(
        r"(?im)^\s*CRITIQUE\[\d+\]\s*STEP\s*=.+?;\s*WHY\s*=.+?;\s*IMPACT\s*=.+$",
        text,
    )
    critique_found = bool(critique_matches)
    step_count = len(critique_matches)
    def collect_markers(pattern: str) -> dict[str, list[str]]:
        records: dict[str, list[str]] = {}
        for item, value in re.findall(pattern, text):
            records.setdefault(item, []).append(value.strip())
        return records

    question_matches = collect_markers(r"(?im)^[ \t]*VERIFY_Q\[(\d+)\][ \t]*:[ \t]*(.*)$")
    answer_matches = collect_markers(r"(?im)^[ \t]*VERIFY_A\[(\d+)\][ \t]*:[ \t]*(.*)$")
    status_matches = collect_markers(
        r"(?im)^[ \t]*VERIFY_STATUS\[(\d+)\][ \t]*=[ \t]*(.*)$"
    )
    all_ids = set(question_matches) | set(answer_matches) | set(status_matches)
    valid_ids = {
        item
        for item in question_matches.keys() & answer_matches.keys() & status_matches.keys()
        if item in {"1", "2", "3"}
        and len(question_matches[item]) == len(answer_matches[item]) == len(status_matches[item]) == 1
        and question_matches[item][0] and answer_matches[item][0]
        and status_matches[item][0].upper() in {"PASS", "FAIL", "UNKNOWN"}
    }
    malformed_count = len(all_ids - valid_ids)
    question_count = len(valid_ids)
    failure_count = sum(1 for item in valid_ids if status_matches[item][0].upper() == "FAIL")
    unknown_count = sum(1 for item in valid_ids if status_matches[item][0].upper() == "UNKNOWN")
    repair_rows = [row.strip() for row in re.findall(
        r"(?im)^[ \t]*LOCAL_REPAIR[ \t]*:[ \t]*(.*)$", text
    )]
    local_repair_requested = bool(
        len(repair_rows) == 1 and repair_rows[0]
        and not re.match(r"(?i)^NONE\b", repair_rows[0])
    )
    return {
        "critique_found": critique_found,
        "critique_step_count": step_count,
        "verification_question_count": question_count,
        "verification_failure_count": failure_count,
        "verification_unknown_count": unknown_count,
        "verification_malformed_count": malformed_count,
        "local_repair_requested": local_repair_requested,
    }


def extract_condition_relations(
    verbatim_question: str, *, extracted_constraints: Sequence[ExplicitConstraint] | None = None,
) -> list[dict[str, Any]]:
    """Build question-visible dependency edges without solving or inferring gold.

    The pure Gate facade may pass the exact extraction it already made from
    this question so the same regex analysis is not run twice.
    """
    constraints = (extract_explicit_constraints(verbatim_question)
                   if extracted_constraints is None else extracted_constraints)
    ordered = next(
        (constraint for constraint in constraints if constraint.kind == "ordered_state_transitions"),
        None,
    )
    relations: list[dict[str, Any]] = []
    if ordered is not None:
        if "ordinal" in ordered.text:
            sequence = ["first", "second", "third"]
            if "fourth" in ordered.text:
                sequence.append("fourth")
        else:
            sequence = ["initial", "next", "terminal"]
        for left, right in zip(sequence, sequence[1:]):
            relations.append(
                {
                    "kind": "ordered_dependency",
                    "from": left,
                    "to": right,
                    "label": f"DEPENDENCY: {left} state precedes and feeds {right} state",
                    "source_span": ordered.source_span,
                }
            )
        relations.append(
            {
                "kind": "terminal_state_integrity",
                "from": sequence[-1],
                "to": "final_answer",
                "label": f"INTEGRITY: final answer must use the {sequence[-1]} state",
                "source_span": ordered.source_span,
            }
        )
    elif len(constraints) >= 2:
        kinds = [constraint.kind for constraint in constraints]
        relations.append(
            {
                "kind": "joint_constraint_consistency",
                "from": kinds[0],
                "to": kinds[1:],
                "label": "INTEGRITY: satisfy all extracted constraints jointly",
                "source_span": " | ".join(c.source_span for c in constraints[:3]),
            }
        )
    return relations


def build_compound_reasoning_support_plan(
    verbatim_question: str,
    *,
    completion_max_tokens: int = 1024,
    thinking_happened: bool = False,
    deterministic_issue_count: int = 0,
    context_tokens: int | None = None,
    context_limit: int | None = None,
    cache_prompt: bool = True,
    independent_cove: bool = False,
    wire_planned_budget: bool = False,
    constraint_verification_states: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Select the existing A-group supports as one bounded execution plan.

    This is a deterministic composition policy, not another agent loop. It reuses
    the existing difficulty planner, condition extractor, bounded self-check and
    retention contract. Backend budget application and cache telemetry remain
    explicitly unclaimed until observed by the existing adapters.
    """
    features = extract_given_input_difficulty_features(verbatim_question)
    relations = extract_condition_relations(verbatim_question)
    self_check_policy = select_self_check_policy(
        verbatim_question,
        thinking_happened=thinking_happened,
        deterministic_issue_count=deterministic_issue_count,
        independent_cove=independent_cove,
    )
    budget_plan = plan_given_input_thinking_budget(
        question_text=verbatim_question,
        completion_max_tokens=completion_max_tokens,
        wire_enabled=wire_planned_budget,
    )
    states = [dict(item) for item in (constraint_verification_states or [])]
    verified_parts = verified_constraint_count(states)
    active_components = ["difficulty_planner", "question_visible_deterministic_audit"]
    if relations:
        active_components.append("condition_dependency_integrity")
    if self_check_policy["decision"] == "self_check_required":
        active_components.extend(("self_refine_critique", "cove_bounded_verification"))
        if independent_cove:
            active_components.append("cove_independent_verification")
    if deterministic_issue_count or relations:
        active_components.append("self_debug_local_repair")

    context_fit = "unknown"
    if context_tokens is not None and context_limit is not None:
        if type(context_tokens) is not int or type(context_limit) is not int:
            raise ValueError("context_tokens and context_limit must be integers or None")
        context_fit = "within_limit" if context_tokens <= context_limit else "over_limit"
    if context_fit == "over_limit":
        context_action = "bounded_restore_then_native_compaction_candidate"
    else:
        context_action = "verbatim_question_plus_existing_kv_reuse"
    # Historical compound experiment only; the Gate calls the pure helpers
    # without importing this checkpoint/gold-lock dependency closure.
    from runtime.mimo_stage1_given_input_checkpoint_policy import (
        max_input_tokens_for_context,
        stage1_checkpoint_policy_rules,
    )
    checkpoint_rules = stage1_checkpoint_policy_rules()
    if context_tokens is None or context_limit is None:
        checkpoint_decision = "unobserved_pending_existing_policy"
    elif context_fit == "within_limit":
        checkpoint_decision = "skip_uncompressed"
    else:
        checkpoint_decision = "existing_policy_selects_backend_candidate_only"

    return {
        "schema": "ai-core.mimo-stage1-compound-reasoning-support-plan/v1",
        "selection_basis": "verbatim_question_difficulty_and_question_visible_constraints",
        "difficulty": features,
        "condition_relation_count": len(relations),
        "condition_integrity_check_enabled": bool(relations),
        "self_check_policy": dict(self_check_policy),
        "active_components": active_components,
        "bounded_execution": {
            "existing_path": "draft_self_check_optional_single_local_revision",
            "max_revision_passes": _MAX_REVISION_PASSES,
            "new_loop": False,
            "new_storage": False,
        },
        "dynamic_budget_linkage": {
            "plan": budget_plan,
            "focus": {
                "deterministic_constraints_checked": len(canonicalize_explicit_constraints(
                    extract_explicit_constraints(verbatim_question)
                )),
                "deterministic_issues_remaining": deterministic_issue_count,
                "semantic_refutation_scope": "unresolved_meaning_and_counterexample_review",
                "constraint_verification_states": states,
                "verified_parts_eligible_for_budget_reduction": verified_parts,
                "resolved_parts_removed_from_reasoning_claim": False,
            },
            "follow_up_policy": "existing_observed_budget_expansion_only",
            "backend_application_claimed": False,
        },
        "context_kv_linkage": {
            "context_tokens_observed": context_tokens,
            "context_limit_observed": context_limit,
            "fit": context_fit,
            "action": context_action,
            "question_retention": "verbatim",
            "unresolved_issue_retention": "forward_to_revision",
            "cache_prompt_requested": bool(cache_prompt),
            "cache_reuse_claimed": False,
            "overflow_compaction": "candidate_only_not_default",
        },
        "checkpoint_continuation_linkage": {
            "policy_schema": checkpoint_rules["schema"],
            "source": "runtime.mimo_stage1_given_input_checkpoint_policy",
            "always_persist_checkpoint": checkpoint_rules["checkpoint"]["always_persist"],
            "protected_fields": list(checkpoint_rules["checkpoint"]["protected_fields"]),
            "checkpoint_decision": checkpoint_decision,
            "max_input_tokens_formula": checkpoint_rules["context"]["max_input_tokens_formula"],
            "computed_max_input_tokens": (
                max_input_tokens_for_context(context_window=context_limit)
                if context_limit is not None else None
            ),
            "native_compaction": "explicit_candidate_only",
            "local_compaction": "explicit_diagnostic_only_rejected_for_adoption",
            "continuation_tail": "existing_policy_appends_exactly_once",
            "new_state_owner": False,
        },
        "public_algorithm_adaptations": [
            "Self-Refine: concrete critique before revision",
            "Chain-of-Verification: bounded verification questions",
            "Self-Debug: repair only criticized steps",
            "CoVe: independent bounded solution before draft-visible critique when enabled",
        ],
    }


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
    completion_max_tokens: int = 1024,
    context_tokens: int | None = None,
    context_limit: int | None = None,
    cache_prompt: bool = True,
    independent_cove: bool = False,
    wire_planned_budget: bool = False,
) -> BoundedTwoPassResult:
    """Run draft → self-check → optional single revision. ``generate`` is injected (tests use fakes)."""
    if max_revision_passes < 0 or max_revision_passes > _MAX_REVISION_PASSES:
        raise ValueError("max_revision_passes must be 0 or 1 for bounded Stage 1 support")

    receipt_assets = public_asset_receipt()
    trace: list[dict[str, Any]] = []
    generate_call_count = 0

    def call_generate(messages: list[dict[str, str]]) -> str:
        nonlocal generate_call_count
        generate_call_count += 1
        return generate(messages)

    first_messages = build_first_pass_messages(verbatim_question)
    trace.extend(first_messages)
    first_answer = call_generate(first_messages)

    det_issues = deterministic_constraint_audit(verbatim_question, first_answer)
    constraint_states = classify_constraint_verification_states(
        verbatim_question,
        first_answer,
        det_issues,
    )
    probe_available, reasoning_present, reasoning_chars = read_first_pass_thinking_from_generate(
        generate,
        explicit_probe=first_pass_thinking_probe,
    )
    thinking_happened = probe_available and reasoning_present and reasoning_chars > 0
    self_check_policy = select_self_check_policy(
        verbatim_question,
        thinking_happened=thinking_happened,
        deterministic_issue_count=len(det_issues),
        independent_cove=independent_cove,
    )
    may_skip_self_check = self_check_policy["decision"] == "self_check_skipped"

    self_check_raw = ""
    independent_cove_raw = ""
    independent_cove_status = "NOT_RUN"
    independent_cove_executed = False
    independent_cove_disagreement = False
    model_issues: list[ContradictionIssue] = []
    diagnostics: dict[str, Any] = parse_self_check_diagnostics("")
    condition_relations = extract_condition_relations(verbatim_question)
    compound_plan = build_compound_reasoning_support_plan(
        verbatim_question,
        completion_max_tokens=completion_max_tokens,
        thinking_happened=thinking_happened,
        deterministic_issue_count=len(det_issues),
        context_tokens=context_tokens,
        context_limit=context_limit,
        cache_prompt=cache_prompt,
        independent_cove=independent_cove,
        wire_planned_budget=wire_planned_budget,
        constraint_verification_states=constraint_states,
    )
    budget_reallocation = reallocate_given_input_thinking_budget(
        compound_plan["dynamic_budget_linkage"]["plan"],
        total_parts=len(canonicalize_explicit_constraints(
            extract_explicit_constraints(verbatim_question)
        )),
        verified_parts=verified_constraint_count(constraint_states),
        completion_max_tokens=completion_max_tokens,
        constraint_states=constraint_states,
        preserve_for_review=bool(
            len(det_issues) > 0
            or any(
                state.get("status") in {"UNKNOWN", "CONTRADICTION"}
                for state in constraint_states
            )
            or independent_cove_disagreement
            or independent_cove_status in {"FAIL", "UNKNOWN"}
        ),
    )
    compound_plan["dynamic_budget_linkage"]["reallocation"] = budget_reallocation
    budget_setter = getattr(generate, "set_reasoning_budget_tokens", None)
    if may_skip_self_check:
        found = False
        all_issues: list[ContradictionIssue] = []
    else:
        if independent_cove:
            independent_messages = build_independent_cove_messages(verbatim_question)
            trace.extend(independent_messages)
            independent_cove_raw = call_generate(independent_messages)
            independent_cove_executed = True
            independent_cove_status = parse_independent_cove_status(independent_cove_raw)
            independent_cove_disagreement = cove_independent_answer_disagrees(
                verbatim_question,
                first_answer,
                independent_cove_raw,
            )
        # CoVe status and answer disagreement only become observable after its
        # bounded call. Recompute the self-check budget here rather than using
        # the pre-CoVe policy result, so an adversarial signal cannot arrive
        # after the budget decision has already been sent.
        if (
            independent_cove_disagreement
            or independent_cove_status in {"FAIL", "UNKNOWN"}
        ):
            budget_reallocation = reallocate_given_input_thinking_budget(
                compound_plan["dynamic_budget_linkage"]["plan"],
                total_parts=len(canonicalize_explicit_constraints(
                    extract_explicit_constraints(verbatim_question)
                )),
                verified_parts=verified_constraint_count(constraint_states),
                completion_max_tokens=completion_max_tokens,
                constraint_states=constraint_states,
                preserve_for_review=True,
            )
            compound_plan["dynamic_budget_linkage"]["reallocation"] = budget_reallocation
        # Independent CoVe must receive the initial planned budget.  Apply any
        # verified-state reallocation only after that independent call, before
        # the bounded self-check/revision path.
        if callable(budget_setter) and wire_planned_budget:
            budget_setter(int(budget_reallocation["reallocated_budget"]))
        check_messages = build_self_check_messages(
            verbatim_question,
            first_answer,
            deterministic_issues=det_issues,
            condition_relations=condition_relations,
            independent_verification=independent_cove_raw if independent_cove else None,
            constraint_states=constraint_states,
        )
        # Do not persist the independent model's raw answer in the trace.  It
        # is supplied to the model for this call only and is represented in
        # the receipt by status/length, never by hidden or free-form content.
        trace.extend([
            {
                **message,
                "content": str(message.get("content", "")).replace(
                    independent_cove_raw[:1600],
                    "[independent verification output redacted]",
                ) if independent_cove_raw else message.get("content", ""),
            }
            for message in check_messages
        ])
        self_check_raw = call_generate(check_messages)
        found, model_issues = parse_self_check_verdict(self_check_raw)
        diagnostics = parse_self_check_diagnostics(self_check_raw)
        verdict_missing = any(issue.code == "self_check_verdict_missing" for issue in model_issues)
        if diagnostics["verification_failure_count"] > 0 and (not found or verdict_missing):
            found = True
            model_issues.append(
                ContradictionIssue(
                    code="cove_verification_failure",
                    detail=(
                        "CoVe verification recorded "
                        f"{diagnostics['verification_failure_count']} FAIL result(s) "
                        "without an explicit contradiction verdict."
                    ),
                )
            )
        if independent_cove_disagreement:
            found = True
            model_issues.append(
                ContradictionIssue(
                    code="cove_independent_disagreement",
                    detail=(
                        "Independent verification produced a different explicit answer "
                        "signature; inspect the draft before accepting it."
                    ),
                    constraint_kind="independent_verification",
                )
            )
        all_issues = list(det_issues)
        if found:
            all_issues.extend(model_issues)

    revised = False
    final_answer = first_answer
    if all_issues and max_revision_passes > 0:
        if callable(budget_setter) and wire_planned_budget:
            revision_reallocation = reallocate_given_input_thinking_budget(
                compound_plan["dynamic_budget_linkage"]["plan"],
                total_parts=max(1, len(canonicalize_explicit_constraints(
                    extract_explicit_constraints(verbatim_question)
                ))),
                verified_parts=verified_constraint_count(constraint_states),
                completion_max_tokens=completion_max_tokens,
                constraint_states=constraint_states,
                preserve_for_review=bool(all_issues),
            )
            compound_plan["dynamic_budget_linkage"]["revision_reallocation"] = revision_reallocation
            budget_setter(int(revision_reallocation["reallocated_budget"]))
        rev_messages = build_revision_messages(verbatim_question, first_answer, all_issues)
        trace.extend(rev_messages)
        final_answer = call_generate(rev_messages)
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
        critique_found=bool(diagnostics["critique_found"]),
        critique_step_count=int(diagnostics["critique_step_count"]),
        verification_question_count=int(diagnostics["verification_question_count"]),
        verification_failure_count=int(diagnostics["verification_failure_count"]),
        verification_unknown_count=int(diagnostics["verification_unknown_count"]),
        verification_malformed_count=int(diagnostics["verification_malformed_count"]),
        local_repair_requested=bool(diagnostics["local_repair_requested"]),
        condition_relation_count=len(condition_relations),
        condition_integrity_check_enabled=bool(condition_relations),
        cove_independent_used=independent_cove_executed,
        cove_independent_status=independent_cove_status,
        cove_independent_output_chars=len(independent_cove_raw),
        cove_independent_disagreement=independent_cove_disagreement,
        generate_call_count=generate_call_count,
        constraint_verification_states=constraint_states,
        compound_reasoning_support_plan=compound_plan,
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
    completion_max_tokens: int = 1024,
) -> dict[str, Any]:
    """Wrap ``run_bounded_two_pass`` with a structured receipt (inject ``generate``; no live model here)."""
    result = run_bounded_two_pass(
        verbatim_question,
        generate=generate,
        max_revision_passes=max_revision_passes,
        completion_max_tokens=completion_max_tokens,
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
        completion_max_tokens: int = 1024,
    ) -> dict[str, Any]:
        receipt = run_given_input_accuracy_support_receipt(
            verbatim_question,
            generate=self.generate,
            max_revision_passes=self.max_revision_passes,
            completion_max_tokens=completion_max_tokens,
            runner_label=runner_label or _GIVEN_INPUT_ACCURACY_ADAPTER,
            extra=extra,
        )
        receipt["given_input_accuracy_adapter"] = _GIVEN_INPUT_ACCURACY_ADAPTER
        receipt["generate_injected"] = True
        return receipt
