"""Read-only A-group policy facade for the existing AI Core Gate.

No model requests, tool execution, checkpoint storage, independent oracle,
gold-lock reads, or service authority are owned here.  The established
question-visible extractors and budget calculation are reused.  Reports
are bounded metadata: no raw question, answer, source span or reasoning.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

if __package__:
    from runtime.mimo_given_input_difficulty import plan_given_input_thinking_budget, reallocate_given_input_thinking_budget
    from runtime.mimo_stage1_given_input_accuracy_support import (
        build_independent_cove_messages,
        build_self_check_messages,
        build_revision_messages,
        parse_self_check_verdict,
        parse_self_check_diagnostics,
        canonicalize_explicit_constraints,
        classify_constraint_verification_states,
        cove_independent_answer_disagrees,
        deterministic_constraint_audit,
        extract_condition_relations,
        extract_explicit_constraints,
        parse_independent_cove_response,
        select_self_check_policy,
        verified_constraint_count,
    )
else:  # direct Dockerfile.gate script / sibling module import
    from mimo_given_input_difficulty import plan_given_input_thinking_budget, reallocate_given_input_thinking_budget
    from mimo_stage1_given_input_accuracy_support import (
        build_independent_cove_messages,
        build_self_check_messages,
        build_revision_messages,
        parse_self_check_verdict,
        parse_self_check_diagnostics,
        canonicalize_explicit_constraints,
        classify_constraint_verification_states,
        cove_independent_answer_disagrees,
        deterministic_constraint_audit,
        extract_condition_relations,
        extract_explicit_constraints,
        parse_independent_cove_response,
        select_self_check_policy,
        verified_constraint_count,
    )

MAX_QUESTION_CHARS = 32768
MAX_ANSWER_CHARS = 32768
# Existing regex extractors inspect ordered and repeated clauses. A long but
# admissible Gate request with thousands of repeated triggers is not a useful
# auto-budget candidate. Decline this support analysis rather than stall the
# private CPU inference queue or arbitrarily discard requirements.
MAX_STRUCTURAL_MARKERS = 64
_STRUCTURAL_MARKER = re.compile(
    r"""(?ix)\b(?:first|initially|1st|second|2nd|third|3rd|fourth|4th|then|next|
      flip|how\s+many|do\s+not|don['’]t|never|must\s+not|does\s+not|did\s+not|
      will\s+not|can\s+not|could\s+not|should\s+not|answer\s+choices)\b|\d+\s*%"""
)


def _question_status(question: str) -> str:
    if not isinstance(question, str):
        raise ValueError("question must be text")
    if not question.strip():
        return "NOT_EVALUATED_EMPTY_INPUT"
    if len(question) > MAX_QUESTION_CHARS:
        return "NOT_EVALUATED_INPUT_LIMIT"
    if sum(1 for _ in _STRUCTURAL_MARKER.finditer(question)) > MAX_STRUCTURAL_MARKERS:
        return "NOT_EVALUATED_INPUT_LIMIT"
    return "ANALYZED"


def _answer_status(answer: str) -> str:
    if not isinstance(answer, str):
        raise ValueError("answer must be text")
    return "ANALYZED" if len(answer) <= MAX_ANSWER_CHARS else "NOT_EVALUATED_ANSWER_LIMIT"


def plan_reasoning_support(
    question: str,
    completion_max_tokens: int,
    *,
    wire_enabled: bool = False,
) -> dict[str, Any]:
    """Plan at most a caller-bounded heuristic reasoning budget.

    Exceeding this helper's analysis bound does not truncate the original
    question, change the caller's request, or reject an otherwise valid Gate
    request.  It simply declines auto-budget selection for that input.
    """
    if type(completion_max_tokens) is not int or completion_max_tokens < 1:
        raise ValueError("completion_max_tokens must be a positive integer")
    if type(wire_enabled) is not bool:
        raise ValueError("wire_enabled must be bool")
    status = _question_status(question)
    if status == "ANALYZED" and completion_max_tokens < 2:
        status = "NOT_EVALUATED_OUTPUT_LIMIT"
    plan: dict[str, Any] = {
        "schema": "ai-core.mimo-reasoning-support-plan/v1",
        "analysis_status": status,
        "thinking_budget_plan": None,
        "constraint_count": None,
        "condition_relation_count": None,
        "self_check_required_if_no_thinking": None,
        "semantic_verified": False,
        "budget_application_claimed": False,
        "basis": "question_visible_heuristics",
    }
    if status != "ANALYZED":
        return plan
    extracted = extract_explicit_constraints(question)
    constraints = canonicalize_explicit_constraints(extracted)
    plan.update(
        thinking_budget_plan=plan_given_input_thinking_budget(
            question_text=question,
            completion_max_tokens=completion_max_tokens,
            wire_enabled=wire_enabled,
        ),
        constraint_count=len(constraints),
        condition_relation_count=len(extract_condition_relations(
            question, extracted_constraints=extracted
        )),
        self_check_required_if_no_thinking=(
            select_self_check_policy(
                question, thinking_happened=False, deterministic_issue_count=0
            )["decision"] == "self_check_required"
        ),
    )
    return plan


def audit_reasoning_support(
    question: str, answer: str, *, thinking_observed: bool = False
) -> dict[str, Any]:
    """Audit only caller-supplied answer text against question-visible checks.

    Findings are review signals (legacy lexical/structural support included),
    not definitive semantic errors, model self-correction, or an acceptance
    result. A verified format does not count as solved reasoning work.
    """
    if type(thinking_observed) is not bool:
        raise ValueError("thinking_observed must be bool")
    q_status, a_status = _question_status(question), _answer_status(answer)
    status = q_status if q_status != "ANALYZED" else a_status
    result: dict[str, Any] = {
        "schema": "ai-core.mimo-reasoning-support-audit/v1",
        "analysis_status": status,
        "audit_status": "NOT_EVALUATED",
        "constraint_count": None,
        "issue_count": None,
        "issue_codes": [],
        "constraint_status_counts": None,
        "verified_parts_eligible_for_budget_reduction": None,
        "self_check_recommended": None,
        "semantic_verified": False,
        "independent_review_performed": False,
        "model_self_correction_verified": False,
        "formal_acceptance_claimed": False,
    }
    if status != "ANALYZED":
        return result

    issues = deterministic_constraint_audit(question, answer)
    states = classify_constraint_verification_states(question, answer, issues)
    counts = Counter(item["status"] for item in states)
    policy = select_self_check_policy(
        question, thinking_happened=thinking_observed,
        deterministic_issue_count=len(issues),
    )
    result.update(
        audit_status=("CANDIDATE_ISSUES" if issues
                      else "NO_CANDIDATE_ISSUES_NOT_VERIFIED"),
        constraint_count=len(states),
        issue_count=len(issues),
        issue_codes=sorted(set(item.code for item in issues)),
        constraint_status_counts={
            name: counts[name]
            for name in ("VERIFIED", "CONTRADICTION", "UNKNOWN", "UNVERIFIED")
        },
        verified_parts_eligible_for_budget_reduction=verified_constraint_count(states),
        self_check_recommended=policy["decision"] == "self_check_required",
    )
    return result


def independent_cove_prompt(question: str) -> list[dict[str, str]]:
    """Build the existing independent verification prompt from only the question.

    Intended for the existing authorized model-request owner.  This function
    neither dispatches nor persists it.  There is deliberately no draft,
    answer, prior model context, grading key, or tool argument.
    """
    if _question_status(question) != "ANALYZED":
        raise ValueError("question is outside independent prompt analysis scope")
    return build_independent_cove_messages(question)


def audit_independent_cove(
    question: str, first_answer: str, independent_output: str
) -> dict[str, Any]:
    """Return only disagreement metadata; CoVe is not an independent oracle.

    The caller must independently establish that the supplied response really
    came from an isolated model call.  Multiple/conflicting markers aren't
    silently interpreted as a valid self-reported status.
    """
    q_status, first_status, independent_status = (
        _question_status(question), _answer_status(first_answer),
        _answer_status(independent_output),
    )
    status = next((s for s in (q_status, first_status, independent_status)
                   if s != "ANALYZED"), "ANALYZED")
    report: dict[str, Any] = {
        "schema": "ai-core.mimo-reasoning-support-cove-observation/v1",
        "analysis_status": status,
        "comparison_status": "NOT_EVALUATED",
        "model_reported_status": None,
        "independent_dispatch_verified": False,
        "semantic_verified": False,
        "formal_acceptance_claimed": False,
    }
    if status != "ANALYZED":
        return report
    # Call the same exact parser as the existing bounded execution owner;
    # malformed CoVe rows produce no disagreement or self-reported PASS.
    parsed = parse_independent_cove_response(independent_output)
    if parsed is None:
        report["comparison_status"] = "NOT_EVALUATED_MALFORMED"
        return report
    report["model_reported_status"] = parsed[1]
    report["comparison_status"] = (
        "DISAGREEMENT_SIGNAL"
        if cove_independent_answer_disagrees(question, first_answer, independent_output)
        else "NO_DISAGREEMENT_SIGNAL_NOT_VERIFIED"
    )
    return report


def prepare_reflection_prompt(question: str, draft: str, phase: str, critique: str | None = None,
                              *, auto_completion_max_tokens: int | None = None):
    """Pure phase planning, preserving existing source policies; no model call."""
    if _question_status(question) != "ANALYZED" or _answer_status(draft) != "ANALYZED":
        raise ValueError("REFLECTION_INPUT_UNAVAILABLE")
    issues = deterministic_constraint_audit(question,draft)
    if len(issues) > MAX_STRUCTURAL_MARKERS:
        raise ValueError("REFLECTION_INPUT_UNAVAILABLE")
    concrete = []
    if phase == "revision" and critique is not None:
        if _answer_status(critique) != "ANALYZED":
            raise ValueError("REFLECTION_INPUT_UNAVAILABLE")
        _, candidates = parse_self_check_verdict(critique)
        concrete = [i for i in candidates if i.code == "self_check_contradiction"
            and "CONTRADICTS" in i.detail.upper()]
    if phase == "revision" and not issues and not concrete:
        raise ValueError("REFLECTION_REVISION_NO_ISSUE")
    if len(issues)+len(concrete) > MAX_STRUCTURAL_MARKERS:
        raise ValueError("REFLECTION_INPUT_UNAVAILABLE")
    states = classify_constraint_verification_states(question,draft,issues)
    relations = extract_condition_relations(question)
    if phase == "self_check":
        messages = build_self_check_messages(question,draft,deterministic_issues=issues,
            condition_relations=relations,constraint_states=states)
    elif phase == "revision":
        messages = build_revision_messages(question,draft,[*issues,*concrete])
    else:
        raise ValueError("REFLECTION_REQUEST_INVALID")
    analysis = None
    if auto_completion_max_tokens is not None:
        initial = plan_given_input_thinking_budget(question_text=question,
            completion_max_tokens=auto_completion_max_tokens,wire_enabled=True)
        preserve = (phase == "self_check" or bool(issues or concrete)
            or any(state["status"] != "VERIFIED" for state in states))
        reallocation = reallocate_given_input_thinking_budget(initial,total_parts=len(states),
            verified_parts=verified_constraint_count(states),constraint_states=states,
            completion_max_tokens=auto_completion_max_tokens,preserve_for_review=preserve)
        plan = {**initial,"thinking_token_ceiling_estimate":reallocation["reallocated_budget"]}
        analysis = {"analysis_status":"ANALYZED","thinking_budget_plan":plan,"constraint_count":len(states),
            "condition_relation_count":len(relations),"self_check_required_if_no_thinking":True,
            "semantic_verified":False,"reallocation_reason":reallocation["reason"],
            "preserve_for_review":preserve,"verified_parts":reallocation["verified_parts"],
            "total_parts":reallocation["total_parts"]}
    return messages,len(issues),len(concrete),analysis


def observe_reflection_result(question: str, phase: str, visible_answer: str):
    """Use original parser/audit; never promote model self-report into proof."""
    result = {"analysis_status":"NOT_EVALUATED_OUTPUT_LIMIT",
        "model_reported_verdict":None, "candidate_issue_count":None,
        "semantic_verified":False,"formal_acceptance_claimed":False,
        "model_self_correction_verified":False}
    if _question_status(question) != "ANALYZED" or _answer_status(visible_answer) != "ANALYZED":
        return result
    if phase == "self_check":
        found, issues = parse_self_check_verdict(visible_answer)
        verdict = ("UNKNOWN" if any(i.code=="self_check_verdict_missing" for i in issues)
            else "CONTRADICTION_FOUND" if found else "NO_CONTRADICTION")
        return {**result,"analysis_status":"ANALYZED","model_reported_verdict":verdict,
            "candidate_issue_count":sum(i.code=="self_check_contradiction" and "CONTRADICTS" in i.detail.upper() for i in issues),
            **parse_self_check_diagnostics(visible_answer)}
    audit = audit_reasoning_support(question,visible_answer)
    return {**result,"analysis_status":audit["analysis_status"],"candidate_issue_count":audit["issue_count"],
        "candidate_audit_status":audit["audit_status"]}
