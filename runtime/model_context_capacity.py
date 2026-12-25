"""Model-local capacity arithmetic; no messages, state, model call, or compaction.

Extracts Stage 1 checkpoint policy's answer-reserve + compaction-buffer
formula for the actual model Gate. A measured token count only proves capacity,
not semantic equivalence, KV reuse, or successful continuation.
"""

def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"invalid {name}")
    return value


def required_context_reserve(output_tokens, margin_tokens):
    return (_positive_int(output_tokens, "output_tokens")
            + _positive_int(margin_tokens, "margin_tokens"))


def maximum_input_tokens(context_tokens, output_tokens, margin_tokens):
    """May be nonpositive: an undersized context is a refusal, not an estimate."""
    return (_positive_int(context_tokens, "context_tokens")
            - required_context_reserve(output_tokens, margin_tokens))


def measured_context_capacity(*, context_tokens, input_tokens, requested_max_tokens,
                              margin_tokens, min_output_tokens):
    """Compute from authenticated backend counts, never from chars or a summary.

    `min_output_tokens` retains the legacy caller's partial-admission policy.
    New callers requiring an exact thinking and answer budget use
    `full_request_fits`; a partial legacy result is not full admission.
    """
    _positive_int(input_tokens, "input_tokens")
    minimum = _positive_int(min_output_tokens, "min_output_tokens")
    maximum = maximum_input_tokens(context_tokens, requested_max_tokens, margin_tokens)
    available = context_tokens - input_tokens - margin_tokens
    full_fit = input_tokens <= maximum
    effective = min(requested_max_tokens, available) if available >= min(minimum, requested_max_tokens) else 0
    return {
        "context_tokens": context_tokens,
        "input_tokens": input_tokens,
        "requested_max_tokens": requested_max_tokens,
        "effective_max_tokens": effective,
        "output_tokens_available": available,
        "margin_tokens": margin_tokens,
        "max_input_tokens_for_full_request": maximum,
        "full_request_fits": full_fit,
        "input_reduction_required_tokens": max(0, input_tokens - maximum),
    }
