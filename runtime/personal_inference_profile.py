"""Model-specific request policy for the existing Core admission path.

This module is pure: no model loading, backend requests, filesystem, resource
reservation, tool execution, or product role/semantic decisions.  Gate remains
the only lease owner; template/weight/usage are measured runtime facts, not
facts supplied by a caller or derived from a model name.

Profile bases: Lord's previously validated personal routes (roles.js,
command-model-gate.js); adopted Notion 07, 13–16; DASD official README
f9518296f844f0f85243fe673376225d13ace9b2; Stage-1 MiMo wire evidence and
STAGE1_LOCKED_SAMPLING in runtime/mimo_public_inference.py.  The values in
BENCHMARK_CANDIDATES are comparison candidates, not production defaults.
"""
from collections.abc import Mapping
from itertools import combinations
import math
import re

PROFILE_SCHEMA = "gace.ai-core.personal-inference-profile/v1"
PERSONAL_IDENTITIES = {
    "deepseek4b": ("/models/DeepSeek-V4-Pro-Qwen3.5-4B.Q4_K_M.gguf", 18187),
    "qwen38": ("/models/Qwen3.8-4B-Q4_K_M.gguf", 18188),
    "mimo9b": ("/models/MiMo-V2.6-Distill-Qwen-9B-Q4_K_M.gguf", 18189),
    "dasd4b": ("/models/DASD-4B-Thinking.Q4_K_M.gguf", 18190),
}
# Preserve source-evidenced baselines and isolate candidates; do not select or
# activate them from a request, infer performance or change live policy.
BENCHMARK_CANDIDATES = {
    "deepseek4b": (
        {"id": "compatibility", "temperature": 0},
        {"id": "design_candidate_low", "temperature": 0.4, "top_p": 0.9,
         "top_k": 40, "presence_penalty": 0},
        {"id": "design_candidate_high", "temperature": 0.6, "top_p": 0.9,
         "top_k": 40, "presence_penalty": 0},
    ),
    "qwen38": (
        {"id": "compatibility", "temperature": 0},
        {"id": "research_candidate", "temperature": 0.6, "top_p": 0.95, "top_k": 20},
        {"id": "research_comparison", "temperature": 1.0, "top_p": 0.95,
         "top_k": 20, "presence_penalty": 1.5},
        *tuple({"id": f"review_presence_{v}", "temperature": 0.6, "top_p": 0.95,
                "top_k": 20, "presence_penalty": v} for v in (0, 0.5, 1.0, 1.5)),
    ),
    "mimo9b": (
        {"id": "compatibility", "temperature": 0},
        {"id": "stage1_measurement_locked", "temperature": 0.4, "seed": 1},
    ),
    "dasd4b": (
        {"id": "official_direct", "temperature": 1.0, "top_p": 1.0,
         "enable_thinking": True},
        {"id": "legacy_two_phase_comparison", "temperature": 0},
    ),
}


def _fail(code):
    # Safe, constant error identifiers; no prompt, token, or payload excerpts.
    raise ValueError(code)


def _finite_number(value):
    return type(value) is int or type(value) is float and math.isfinite(value)


def _bounded_number(value, minimum, maximum, *, strict_min=False):
    return (_finite_number(value)
            and (value > minimum if strict_min else value >= minimum)
            and value <= maximum)


def validate_personal_model_spec(model, spec):
    """Bind declared personal route exactly, without claiming GGUF identity.

    Invoke for owner-configured personal specs, not for legacy model policy
    or mock model aliases.  Actual file digest, generation template and
    resource readback remain the existing host qualification.
    """
    if model not in PERSONAL_IDENTITIES or not isinstance(spec, Mapping):
        _fail("PERSONAL_PROFILE_MODEL_INVALID")
    expected_id, expected_port = PERSONAL_IDENTITIES[model]
    if (spec.get("model_id") != expected_id
            or type(spec.get("gate_port")) is not int
            or spec["gate_port"] != expected_port):
        _fail("PERSONAL_PROFILE_ROUTE_MISMATCH")
    if "cpu_limit" in spec and not _bounded_number(spec["cpu_limit"], 0, 64, strict_min=True):
        _fail("PERSONAL_PROFILE_RESOURCE_INVALID")
    if "memory_limit_bytes" in spec and (type(spec["memory_limit_bytes"]) is not int
                                            or spec["memory_limit_bytes"] <= 0):
        _fail("PERSONAL_PROFILE_RESOURCE_INVALID")
    return {"model": model, "model_id": expected_id, "gate_port": expected_port,
            "weight_status": "NOT_VERIFIED", "template_status": "NOT_VERIFIED"}


def validate_personal_inference_profile(model, purpose, payload, support):
    """Validate and project only model-specific *requested* settings.

    Gate performs auth, support-envelope validation, owner opt-in, native
    token preflight, budget arithmetic, lease and actual backend dispatch.
    Do not copy request content or arbitrary template metadata into receipts.
    No fields are written into payload; no candidate sampling is silently
    activated.  Purpose is a caller hint, not authority or evidence.
    """
    if model not in PERSONAL_IDENTITIES:
        _fail("PERSONAL_PROFILE_MODEL_INVALID")
    if (not isinstance(purpose, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", purpose)
            or not isinstance(payload, Mapping) or not isinstance(support, Mapping)):
        _fail("PERSONAL_PROFILE_REQUEST_INVALID")
    rules = {
        # Existing llama.cpp controls. Conservative finite wire boundaries;
        # not preferred model values and not a generation-token cap.
        "temperature": lambda v: _bounded_number(v, 0, 2),
        "top_p": lambda v: _bounded_number(v, 0, 1),
        "min_p": lambda v: _bounded_number(v, 0, 1),
        "top_k": lambda v: type(v) is int and 0 <= v <= 2**31 - 1,
        "seed": lambda v: type(v) is int and -1 <= v <= 2**32 - 1,
        "presence_penalty": lambda v: _bounded_number(v, -2, 2),
        "frequency_penalty": lambda v: _bounded_number(v, -2, 2),
        "repeat_penalty": lambda v: _bounded_number(v, 0, 10, strict_min=True),
    }
    sampling = {}
    for key, valid in rules.items():
        if key in payload:
            if not valid(payload[key]):
                _fail("PERSONAL_PROFILE_SAMPLING_INVALID")
            sampling[key] = payload[key]
        else:
            sampling[key] = None
    template_args = payload.get("chat_template_kwargs", {})
    if not isinstance(template_args, Mapping):
        _fail("PERSONAL_PROFILE_THINKING_INVALID")
    thinking = template_args.get("enable_thinking")
    if "enable_thinking" in template_args and type(thinking) is not bool:
        _fail("PERSONAL_PROFILE_THINKING_INVALID")
    cache_prompt = payload.get("cache_prompt")
    if "cache_prompt" in payload and type(cache_prompt) is not bool:
        _fail("PERSONAL_PROFILE_CACHE_INVALID")
    # DASD is the official native thinking-only model; explicit disable is
    # incompatible with this *native* profile. Previous legacy two-phase
    # requests go through their unchanged, separately selected route.
    if model == "dasd4b" and thinking is False:
        _fail("PERSONAL_PROFILE_DASD_THINKING_REQUIRED")
    budget = payload.get("reasoning_budget_tokens", payload.get("thinking_budget_tokens"))
    if budget is not None and (type(budget) is not int or budget < 0):
        _fail("PERSONAL_PROFILE_THINKING_INVALID")
    if budget is not None and budget > 0 and thinking is False:
        _fail("PERSONAL_PROFILE_THINKING_CONFLICT")
    # The Gate owns alias and answer-reserve arithmetic.  This check does
    # not derive physical support from the model's public architecture.
    if support.get("budget_mode") == "native_ceiling" and (model != "dasd4b" or purpose != "advisory"):
        _fail("PERSONAL_PROFILE_NATIVE_CEILING_UNQUALIFIED")
    if support.get("budget_mode") == "auto" and model != "mimo9b":
        _fail("PERSONAL_PROFILE_AUTO_UNQUALIFIED")
    official = (model == "dasd4b" and sampling["temperature"] == 1
                and sampling["top_p"] == 1 and thinking is True)
    variant = "official-native-request" if official else "explicit-request"
    if model == "qwen38":
        # Keep research and review receipts distinct where a caller declares
        # the purpose; this label does not prove fresh context or independence.
        variant = {"research": "research-request", "review": "review-request",
                   "researcher": "research-request", "local_reviewer": "review-request"}.get(purpose, variant)
    return {
        "profile_id": f"personal/{model}/{variant}/v1",
        "sampling_requested": sampling,
        "thinking_requested": thinking,
        "cache_prompt_requested": cache_prompt,
        "settings_application_status": "UNCONFIRMED",
    }


NATIVE_DEFAULT_SETTINGS = frozenset({
    "temperature","top_p","min_p","top_k","seed","presence_penalty",
    "frequency_penalty","repeat_penalty","enable_thinking"})


def validate_native_inference_defaults(model, defaults):
    """Validate owner opt-in defaults with exactly existing model-profile rules."""
    if not isinstance(defaults,Mapping) or set(defaults)-NATIVE_DEFAULT_SETTINGS:
        _fail("PERSONAL_PROFILE_DEFAULTS_INVALID")
    payload = {key:value for key,value in defaults.items() if key!="enable_thinking"}
    if "enable_thinking" in defaults:
        payload["chat_template_kwargs"]={"enable_thinking":defaults["enable_thinking"]}
    validate_personal_inference_profile(model,"owner_defaults",payload,{"budget_mode":"explicit"})
    return dict(defaults)


def apply_native_inference_defaults(model, defaults, payload, support):
    """Select only absent settings; no caller overrides and no physical claims."""
    defaults=validate_native_inference_defaults(model,defaults)
    source={}
    for key in sorted(NATIVE_DEFAULT_SETTINGS-{"enable_thinking"}):
        if key in payload:
            source[key]="CALLER"
        elif key in defaults:
            payload[key]=defaults[key]
            source[key]="OWNER_DEFAULT"
        else:
            source[key]="UNSPECIFIED"
    params=payload.get("chat_template_kwargs",{})
    if not isinstance(params,Mapping):
        _fail("PERSONAL_PROFILE_THINKING_INVALID")
    if "enable_thinking" in params:
        source["enable_thinking"]="CALLER"
    elif support.get("budget_mode")=="auto":
        # Explicit auto-mode intent takes priority over an ordinary default.
        source["enable_thinking"]="AUTO_PLAN"
    elif "enable_thinking" in defaults:
        payload["chat_template_kwargs"]={**params,"enable_thinking":defaults["enable_thinking"]}
        source["enable_thinking"]="OWNER_DEFAULT"
    else:
        source["enable_thinking"]="UNSPECIFIED"
    return source


def personal_lease_conflict(model, active_models, orphaned_models=(), transitioning_models=(), *, small_model_limit=2):
    """Pure guard for sole Coordinator while its existing lock is held.

    Unknown outcome/orphan and a cold transition both reserve capacity; caller
    excludes its own ongoing transition when rechecking after start. Legacy
    models remain governed by the old generic admission rules, but no model
    can overlap a personal MiMo inference or reservation. No second scheduler,
    no assumption about resident vs active RAM, no admission side effect.
    """
    if type(small_model_limit) is not int or not 1 <= small_model_limit <= 4:
        _fail("PERSONAL_PROFILE_LEASE_INPUT_INVALID")
    groups = (active_models, orphaned_models, transitioning_models)
    if (not isinstance(model, str) or not model or
            any(isinstance(g, (str, bytes, Mapping)) for g in groups)):
        _fail("PERSONAL_PROFILE_LEASE_INPUT_INVALID")
    try:
        occupied = set().union(*[set(g) for g in groups])
    except TypeError:
        _fail("PERSONAL_PROFILE_LEASE_INPUT_INVALID")
    if any(not isinstance(m, str) or not m for m in occupied):
        _fail("PERSONAL_PROFILE_LEASE_INPUT_INVALID")
    personal = set(PERSONAL_IDENTITIES)
    if not (({model} | occupied) & personal):
        return None
    if model in occupied:
        return "MODEL_CONCURRENCY_LIMIT"
    if model == "mimo9b" and occupied or "mimo9b" in occupied:
        return "GLOBAL_CONCURRENCY_LIMIT"
    if (model in personal or occupied & personal) and len(occupied) >= small_model_limit:
        return "GLOBAL_CONCURRENCY_LIMIT"
    return None


def personal_capacity_observation(specs, *, max_resident, max_active):
    """Numerical ceilings only for owner comparison, never Host admission.

    CPU is reported for physically allowed *active* sets. RAM remains based
    on all resident sets, including idle weights/KV, irrespective of active
    exclusion. Cold-start/handoff CPU, current memory, cgroup enforcement,
    parent limits and actual pressure need existing Host checks; do not use
    this arithmetic to relax verify_parent_budget or handoff safety.
    """
    if (not isinstance(specs, Mapping) or not specs
            or any(m not in PERSONAL_IDENTITIES for m in specs)
            or type(max_resident) is not int or type(max_active) is not int
            or not 1 <= max_active <= max_resident <= len(specs)):
        _fail("PERSONAL_PROFILE_RESOURCE_INVALID")
    for model, spec in specs.items():
        validate_personal_model_spec(model, spec)
        if ("cpu_limit" not in spec or "memory_limit_bytes" not in spec):
            _fail("PERSONAL_PROFILE_RESOURCE_INVALID")
    active_sets = [combo for n in range(1, max_active + 1)
                   for combo in combinations(specs, n)
                   if (len(combo) == 1 or ("mimo9b" not in combo and len(combo) <= 2))]
    resident_sets = list(combinations(specs, max_resident))
    # Return observed/configured facts, not an invented 6 or 8-core ceiling.
    return {"active_cpu_upper_bound": max(sum(specs[m]["cpu_limit"] for m in row) for row in active_sets),
            "resident_ram_upper_bound_bytes": max(sum(specs[m]["memory_limit_bytes"] for m in row) for row in resident_sets),
            "permitted_active_sets": [list(row) for row in active_sets],
            "host_status": "NOT_VERIFIED"}
