"""Given-input difficulty signals from verbatim question text only (no gold leakage)."""
from __future__ import annotations

import re
from typing import Any, Mapping

_DIFFICULTY_LEVELS = ("low", "medium", "high")

_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_QUANTITY_QUERY_RE = re.compile(
    r"(?i)\b("
    r"how\s+many|how\s+much|what\s+was\s+the\s+total|what\s+percentage|"
    r"how\s+many\s+more|wage\s+on\s+the|does\s+each\s+package\s+have"
    r")\b"
)
_REMAINING_DELTA_RE = re.compile(
    r"(?i)\b("
    r"remaining|end\s+up\s+with|there\s+are\s+now|there\s+were\s+\d+|"
    r"already\s+put\s+in|did\s+(?:he|she|they)\s+(?:store|cut)|of\s+the\s+remaining"
    r")\b"
)
_LETTER_CONCAT_RE = re.compile(
    r'(?i)take\s+the\s+last\s+letters?\s+of\s+each\s+words?\s+in\s+".+"\s+and\s+concatenate'
)
_COIN_FLIP_RE = re.compile(r"(?i)\bcoin\s+is\s+heads\s+up\b|\bdoes\s+not\s+flip\s+the\s+coin\b")
_ANSWER_CHOICES_RE = re.compile(r"(?i)\banswer\s+choices\s*:")
_SYMBOLIC_VARIABLES_RE = re.compile(r"(?i)\b\d+\s+\w+\s+of\s+\w+\s+cost\s+([A-Z])\s|cents,\s+how\s+much\s+will\s+([A-Z])\s")
_PERCENT_CHAIN_RE = re.compile(r"(?i)\d+\s*%\s+.+\s+of\s+the\s+remaining")
_NAME_TOKEN_RE = re.compile(r"\b([A-Z][a-z]{2,})\b")
_NAME_STOPWORDS = frozenset(
    {
        "The",
        "During",
        "What",
        "Answer",
        "Choices",
        "If",
        "But",
        "How",
        "Take",
        "Note",
        "That",
        "There",
        "After",
        "Each",
        "She",
        "His",
        "Her",
        "Mom",
        "Is",
        "In",
        "A",
        "Of",
        "And",
    }
)
_SENTENCE_SPLIT_RE = re.compile(r"[.?!]+\s+")


def _named_actor_count(text: str) -> int:
    names = {
        match.group(1)
        for match in _NAME_TOKEN_RE.finditer(text)
        if match.group(1) not in _NAME_STOPWORDS
    }
    return len(names)


def _multi_clause_score(text: str) -> int:
    sentences = [part for part in _SENTENCE_SPLIT_RE.split(text.strip()) if part]
    score = 0
    if len(sentences) >= 3:
        score += 2
    elif len(sentences) == 2:
        score += 1
    if _ANSWER_CHOICES_RE.search(text):
        score += 2
    if text.count(",") >= 3:
        score += 1
    return score


def _tier_from_score(
    score: int,
    *,
    letter_concat: bool,
    coin_flip: bool,
    named_actors: int,
) -> int:
    if letter_concat:
        return 2
    if coin_flip and named_actors >= 4:
        return 2
    if score <= 3:
        return 0
    if score <= 6:
        return 1
    return 2


def _difficulty_score(text: str) -> tuple[int, dict[str, Any]]:
    numbers = _NUMBER_RE.findall(text)
    quantity_query = bool(_QUANTITY_QUERY_RE.search(text))
    remaining_delta = bool(_REMAINING_DELTA_RE.search(text))
    letter_concat = bool(_LETTER_CONCAT_RE.search(text))
    coin_flip = bool(_COIN_FLIP_RE.search(text))
    answer_choices = bool(_ANSWER_CHOICES_RE.search(text))
    percent_chain = bool(_PERCENT_CHAIN_RE.search(text))
    symbolic_variables = bool(_SYMBOLIC_VARIABLES_RE.search(text) or re.search(r"(?i)\b\d+\s+\w+.*\b[A-Z]\s+cents\b", text))
    named_actors = _named_actor_count(text)
    multi_clause = _multi_clause_score(text)
    multi_operand = len(numbers) >= 3 and quantity_query

    score = 0
    if letter_concat:
        score += 3
    if coin_flip:
        score += 2
    if percent_chain:
        score += 3
    if symbolic_variables and quantity_query:
        score += 2
    if answer_choices and not letter_concat:
        score += 1
    score += min(2, multi_clause)
    if named_actors >= 3:
        score += 2
    elif named_actors >= 1:
        score += 1
    if remaining_delta:
        score += 1
    if multi_operand:
        score += 1
    if quantity_query:
        score += 1

    signals = {
        "quantity_query": quantity_query,
        "remaining_or_delta": remaining_delta,
        "named_actor_count": named_actors,
        "letter_concat_task": letter_concat,
        "coin_flip_logic": coin_flip,
        "answer_choices_present": answer_choices,
        "symbolic_variables": symbolic_variables,
        "percent_chain": percent_chain,
        "multi_clause_score": multi_clause,
        "multi_operand_word_problem": multi_operand,
        "number_count": len(numbers),
    }
    return score, signals


def extract_given_input_difficulty_features(question_text: str) -> dict[str, Any]:
    """Derive difficulty features using only the verbatim exercise question."""
    if not isinstance(question_text, str) or not question_text.strip():
        raise ValueError("question_text must be a non-empty string")
    text = question_text.strip()
    score, signals = _difficulty_score(text)
    tier = _tier_from_score(
        score,
        letter_concat=signals["letter_concat_task"],
        coin_flip=signals["coin_flip_logic"],
        named_actors=signals["named_actor_count"],
    )
    level = _DIFFICULTY_LEVELS[tier]

    return {
        "schema": "ai-core.mimo-given-input-difficulty-features/v1",
        "basis": "verbatim_question_text_only",
        "char_length": len(text),
        "word_count": len(re.findall(r"\S+", text)),
        "signals": signals,
        "score": score,
        "tier": tier,
        "level": level,
    }


def _answer_reserve_for_tier(tier: int, completion_max_tokens: int) -> int:
    floor_by_tier = (96, 160, 256)[tier]
    capped = max(48, completion_max_tokens // 5)
    return min(completion_max_tokens - 1, max(floor_by_tier, capped))


def _cli_budget_for_tier(tier: int, completion_max_tokens: int, answer_reserve: int) -> int:
    """Map difficulty to server --reasoning-budget intent (never defaults to fixed 32)."""
    headroom = max(0, completion_max_tokens - answer_reserve)
    tier_targets = (128, 320, 512)
    target = min(tier_targets[tier], headroom) if headroom else 0
    if headroom <= 0:
        return 0
    # Never request more reasoning tokens than the completion budget can
    # actually provide. A tiny completion budget is a caller constraint, not
    # permission to claim a 64-token floor and silently clip it later.
    return min(target, headroom)


def plan_given_input_thinking_budget(
    *,
    question_text: str,
    completion_max_tokens: int,
    server_cli_budget_override: int | None = None,
    wire_enabled: bool = False,
) -> dict[str, Any]:
    """Plan CLI --reasoning-budget intent and answer-token reserve for a given-input item."""
    if type(completion_max_tokens) is not int or completion_max_tokens < 2:
        raise ValueError("completion_max_tokens must be an integer >= 2")

    features = extract_given_input_difficulty_features(question_text)
    tier = features["tier"]
    answer_token_reserve = _answer_reserve_for_tier(tier, completion_max_tokens)
    dynamic_cli = _cli_budget_for_tier(tier, completion_max_tokens, answer_token_reserve)

    if server_cli_budget_override is not None:
        if type(server_cli_budget_override) is not int:
            raise ValueError("server_cli_budget_override must be int or None")
        cli_budget_intent = (
            server_cli_budget_override
            if server_cli_budget_override < 0
            else min(server_cli_budget_override, max(0, completion_max_tokens - answer_token_reserve))
        )
        budget_source = "env_override_MIMO_SERVER_REASONING_BUDGET"
    else:
        cli_budget_intent = dynamic_cli
        budget_source = "difficulty_dependent_dynamic"

    if cli_budget_intent >= 0:
        thinking_ceiling = min(cli_budget_intent, max(0, completion_max_tokens - answer_token_reserve))
    else:
        thinking_ceiling = max(0, completion_max_tokens - answer_token_reserve)

    return {
        "schema": "ai-core.mimo-given-input-thinking-budget-plan/v1",
        "difficulty": features,
        "completion_max_tokens": completion_max_tokens,
        "answer_token_reserve": answer_token_reserve,
        "server_cli_reasoning_budget_intent": cli_budget_intent,
        "server_cli_argv": ["--reasoning-budget", str(cli_budget_intent)],
        "budget_source": budget_source,
        "thinking_token_ceiling_estimate": thinking_ceiling,
        "per_request_reasoning_budget": {
            "wire_enabled": wire_enabled,
            "canonical_field": "reasoning_budget_tokens",
            "legacy_field_not_sent": "reasoning_budget",
            "claimed_applied": False,
            "note": (
                (
                    "per-request reasoning_budget_tokens is enabled for this plan; "
                    "backend sampler application remains unverified"
                )
                if wire_enabled
                else (
                    "per-request reasoning_budget_tokens is opt-in; this plan does not send it "
                    "unless wire_enabled; backend sampler application remains unverified"
                )
            ),
        },
        "not_adopted_reference": {
            "fixed_cli_or_per_request_32": "NOT_ADOPTED (T17e1 mechanism evidence; do not use as default)",
            "reasoning_format_default": "NOT_ADOPTED unless explicitly set via MIMO_REASONING_FORMAT",
            "dynamic_thinking_budget_policy": (
                "CONNECTED_NOT_MEASURED (Harness wire reached one live request; backend "
                "application and Stage 1 corpus effect remain unverified)"
            ),
        },
        "policy_note": (
            "Difficulty-dependent planning records CLI --reasoning-budget intent and answer-token reserve "
            "without claiming server application; rejects universal fixed budget 32."
        ),
    }


def reallocate_given_input_thinking_budget(
    initial_plan: Mapping[str, Any],
    *,
    total_parts: int,
    verified_parts: int | None = None,
    resolved_parts: int | None = None,
    completion_max_tokens: int | None = None,
    constraint_states: list[Mapping[str, Any]] | tuple[Mapping[str, Any], ...] | None = None,
    preserve_for_review: bool = False,
) -> dict[str, Any]:
    """Reallocate only for constraints with explicit verification evidence.

    ``resolved_parts`` is retained as a compatibility alias, but callers must
    now pass the count of VERIFIED constraints.  A missing/unknown constraint
    is not evidence that it is resolved.  This is a pure policy calculation;
    backend application remains unclaimed until observed.
    """
    if not isinstance(initial_plan, Mapping) or initial_plan.get("schema") != (
        "ai-core.mimo-given-input-thinking-budget-plan/v1"
    ):
        raise ValueError("initial_plan must be a thinking-budget plan")
    if type(total_parts) is not int or total_parts < 0:
        raise ValueError("total_parts must be a non-negative int")
    if verified_parts is None:
        verified_parts = resolved_parts
    elif resolved_parts is not None and resolved_parts != verified_parts:
        raise ValueError("verified_parts and resolved_parts disagree")
    if type(verified_parts) is not int or verified_parts < 0:
        raise ValueError("verified_parts must be a non-negative int")
    if verified_parts > total_parts:
        raise ValueError("verified_parts cannot exceed total_parts")
    if type(preserve_for_review) is not bool:
        raise ValueError("preserve_for_review must be bool")
    initial = initial_plan.get("server_cli_reasoning_budget_intent")
    reserve = initial_plan.get("answer_token_reserve")
    planned_completion = initial_plan.get("completion_max_tokens")
    if type(initial) is not int or type(reserve) is not int or type(planned_completion) is not int:
        raise ValueError("initial_plan lacks numeric budget fields")
    if completion_max_tokens is None:
        completion_max_tokens = planned_completion
    if type(completion_max_tokens) is not int or completion_max_tokens < 2:
        raise ValueError("completion_max_tokens must be an integer >= 2")
    if preserve_for_review:
        target = min(initial, max(0, completion_max_tokens - reserve)) if initial >= 0 else initial
        return {
            "schema": "ai-core.mimo-given-input-thinking-budget-reallocation/v1",
            "initial_budget": initial,
            "reallocated_budget": target,
            "total_parts": total_parts,
            "verified_parts": verified_parts,
            "resolved_parts": verified_parts,
            "unresolved_parts": max(0, total_parts - verified_parts),
            "weighted_reallocation": False,
            "total_constraint_weight": 0,
            "unresolved_constraint_weight": 0,
            "completion_max_tokens": completion_max_tokens,
            "reason": "preserve_initial_budget_for_adversarial_review",
            "application_claimed": False,
        }
    unresolved = max(0, total_parts - verified_parts)
    headroom = max(0, completion_max_tokens - reserve)
    weighted_reallocation = False
    total_weight = 0
    unresolved_weight = 0
    if constraint_states is not None:
        if len(constraint_states) != total_parts:
            raise ValueError("constraint_states length must equal total_parts")
        weights = []
        for state in constraint_states:
            kind = str(state.get("kind") or "")
            # Generic semantic-complexity classes, not problem-specific rules.
            # Surface shape checks are cheap; quantities, dependencies, and
            # semantic conditions retain more budget when unresolved.
            weight = {
                "format": 1,
                "answer_shape": 1,
                "yes_no_response": 1,
                "multiple_choice": 2,
                "prohibition": 2,
                "no_flip_action": 2,
                "last_letter_concatenation": 2,
                "ordered_state_transitions": 3,
                "term_definition": 3,
                "visible_operands": 3,
                "percentage_or_rate": 3,
                "quantity_or_aggregate": 3,
            }.get(kind, 3)
            weights.append(weight)
        total_weight = sum(weights)
        unresolved_weight = sum(
            weight
            for weight, state in zip(weights, constraint_states)
            if (
                state.get("status") != "VERIFIED"
                or state.get("reasoning_reduction_eligible") is not True
            )
        )
        weighted_reallocation = total_weight > 0
    if total_parts == 0 or verified_parts == 0 or initial < 0:
        target = min(initial, headroom) if initial >= 0 else initial
        reason = "retain_initial_budget_without_verified_resolved_parts"
    elif verified_parts == total_parts:
        # All eligible constraints being mechanically verified does not mean
        # the answer/revision pass needs one token. Preserve the planner's
        # difficulty budget and answer reserve; this avoids turning a count of
        # verified surface conditions into artificial starvation.
        target = min(initial, headroom)
        reason = "retain_initial_budget_after_all_constraints_verified"
    elif not weighted_reallocation:
        # A count-only fallback cannot distinguish a cheap shape check from a
        # difficult semantic condition. Preserve the planner budget rather
        # than silently under-budgeting an unweighted remainder.
        target = min(initial, headroom)
        reason = "retain_initial_budget_without_condition_complexity_evidence"
    else:
        scaled = (initial * unresolved_weight + total_weight - 1) // total_weight
        # Do not use a fixed token floor as a claimed optimum. The bounded
        # planner may keep one token when the computed remainder is zero; the
        # independent CoVe pass is never routed through this value.
        target = min(initial, max(1, scaled), headroom)
        reason = "reallocate_remaining_budget_by_unresolved_constraint_complexity"
    return {
        "schema": "ai-core.mimo-given-input-thinking-budget-reallocation/v1",
        "initial_budget": initial,
        "reallocated_budget": target,
        "total_parts": total_parts,
        "verified_parts": verified_parts,
        "resolved_parts": verified_parts,
        "unresolved_parts": unresolved,
        "weighted_reallocation": weighted_reallocation,
        "total_constraint_weight": total_weight,
        "unresolved_constraint_weight": unresolved_weight,
        "completion_max_tokens": completion_max_tokens,
        "reason": reason,
        "application_claimed": False,
    }


def plan_follow_up_thinking_budget(
    initial_plan: Mapping[str, Any],
    *,
    terminal_effect: str | None,
    completion_complete: bool,
    observation_verified: bool = False,
    expansion_count: int = 0,
    max_expansions: int = 1,
) -> dict[str, Any]:
    """Choose one bounded follow-up budget from observed terminal evidence.

    This is a policy calculation only. It never treats a missing observation as
    a failure, never retries a naturally completed answer, and never permits an
    unbounded budget loop. The caller remains responsible for executing the
    existing request path and recording the resulting evidence.
    """
    if initial_plan.get("schema") != "ai-core.mimo-given-input-thinking-budget-plan/v1":
        raise ValueError("initial_plan must be a thinking-budget plan")
    if terminal_effect not in {None, "budget_forced_end", "natural_end"}:
        raise ValueError("unsupported terminal_effect")
    if type(expansion_count) is not int or expansion_count < 0:
        raise ValueError("expansion_count must be a non-negative int")
    if type(max_expansions) is not int or max_expansions < 0:
        raise ValueError("max_expansions must be a non-negative int")

    current = initial_plan.get("server_cli_reasoning_budget_intent")
    completion_max_tokens = initial_plan.get("completion_max_tokens")
    answer_reserve = initial_plan.get("answer_token_reserve")
    if type(current) is not int or type(completion_max_tokens) is not int or type(answer_reserve) is not int:
        raise ValueError("initial_plan lacks numeric budget fields")
    # The initial estimate is the selected budget, not the available expansion
    # headroom. Keep the answer reserve and derive the bounded ceiling from the
    # same completion budget used by the original plan.
    ceiling = max(0, completion_max_tokens - answer_reserve)

    eligible = (
        not completion_complete
        and terminal_effect == "budget_forced_end"
        and observation_verified
        and expansion_count < max_expansions
        and current >= 0
        and ceiling > current
    )
    if eligible:
        next_budget = min(ceiling, max(current + 128, current * 2))
        if next_budget > current:
            return {
                "schema": "ai-core.mimo-follow-up-thinking-budget-plan/v1",
                "action": "expand_once",
                "initial_budget": current,
                "next_budget": next_budget,
                "expansion_count": expansion_count + 1,
                "max_expansions": max_expansions,
                "reason": "budget_forced_end_with_incomplete_completion",
                "evidence_required": ["request_attribution_verified", "trace_budget_matches_request"],
                "application_claimed": False,
            }
    return {
        "schema": "ai-core.mimo-follow-up-thinking-budget-plan/v1",
        "action": "stop",
        "initial_budget": current,
        "next_budget": None,
        "expansion_count": expansion_count,
        "max_expansions": max_expansions,
        "reason": (
            "complete_or_natural_end"
            if completion_complete or terminal_effect == "natural_end"
            else (
                "observation_not_verified"
                if terminal_effect == "budget_forced_end" and not observation_verified
                else "not_eligible_for_observed_budget_expansion"
            )
        ),
        "evidence_required": ["request_attribution_verified", "trace_budget_matches_request"],
        "application_claimed": False,
    }


def build_disposable_llama_server_argv_from_plan(
    plan: dict[str, Any],
    *,
    model_path: str = "/models/placeholder.gguf",
    template_sampling_cache_receipt: dict[str, Any] | None = None,
    port: int | None = None,
) -> dict[str, Any]:
    """Assemble disposable llama-server argv from a thinking-budget plan (does not launch server)."""
    if plan.get("schema") != "ai-core.mimo-given-input-thinking-budget-plan/v1":
        raise ValueError("plan must be a given-input thinking-budget plan receipt")
    argv: list[str] = ["/app/llama-server", "-m", model_path]
    if port is not None:
        if type(port) is not int or port < 1:
            raise ValueError("invalid port")
        argv.extend(["--port", str(port)])
    if template_sampling_cache_receipt is not None:
        for key in ("cache_reuse", "jinja", "reasoning"):
            block = template_sampling_cache_receipt.get("server_cli_intent", {}).get(key)
            if isinstance(block, dict) and isinstance(block.get("argv"), list):
                argv.extend(block["argv"])
    budget_argv = plan.get("server_cli_argv")
    if not isinstance(budget_argv, list) or len(budget_argv) != 2:
        raise ValueError("plan.server_cli_argv must be ['--reasoning-budget', N]")
    argv.extend(budget_argv)
    return {
        "schema": "ai-core.mimo-disposable-llama-server-argv/v1",
        "argv": argv,
        "recorded_only": True,
        "application_claimed": False,
        "note": "argv assembly only; starting llama-server or loading models is out of scope",
    }
