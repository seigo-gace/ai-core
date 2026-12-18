import json

base = "/runs"
specs = [
    ("baseline-adaptive-old-wrapper", "diag-record-fix-600-step12-s1", True,
     "ai-core-mimo-harness:timeout-20261217-r4",
     "sha256:129aea2cd52e56f6e410140940ef40077bfb73c07d7e5af8ecf099d815d773c3",
     "5221a7fe3e96b9ee29284c48e0da0361d1acf443"),
    ("formal-adaptive-effgen", "diag-effgen-600-step12-s1-adaptive", True,
     "ai-core-mimo-harness:effgen-20261217-r7",
     "sha256:b032ace632c1010e0aa18bcbe973181db39ddd01b9b6418141a6df8359c4ca89",
     "effgen-20261217-r7-working-tree"),
    ("nonadaptive-effgen", "diag-effgen-600-step12-s1", False,
     "ai-core-mimo-harness:effgen-20261217-r7",
     "sha256:b032ace632c1010e0aa18bcbe973181db39ddd01b9b6418141a6df8359c4ca89",
     "effgen-20261217-r7-working-tree"),
]

conditions = []
results = []
for label, dirname, adaptive, image, digest, harness_revision in specs:
    data = json.load(open(f"{base}/{dirname}/receipt.json", encoding="utf-8"))
    generation = data.get("generation", {})
    identity = data.get("execution_identity", {})
    profile = data.get("capability_profile", {})
    adaptive_data = profile.get("adaptive_inference", {})
    perf = data.get("performance", {})
    optimizer = profile.get("prompt_optimization")
    events = adaptive_data.get("output_budget_adaptation", {}).get("events", [])
    conditions.append({
        "run": label,
        "eligible_for_formal_comparison": label != "baseline-adaptive-old-wrapper",
        "eligibility_reason": (
            "old GNU-timeout wrapper signaled the docker client, not the harness container; "
            "receipt is retained for diagnostic baseline only"
            if label == "baseline-adaptive-old-wrapper"
            else "eligible treatment row; bounded detached-container timeout contract"
        ),
        "temperature": generation.get("temperature"),
        "seed": generation.get("seed"),
        "step_limit": adaptive_data.get("effort_plan", {}).get("requested_step_limit"),
        "timeout_seconds": 600,
        "requested_max_tokens": generation.get("requested_max_tokens"),
        "initial_max_tokens": generation.get("max_tokens"),
        "adaptive": adaptive_data.get("enabled"),
        "context_window": identity.get("context_window"),
        "effgen": bool(optimizer and optimizer.get("enabled")),
        "image": image,
        "image_digest": digest,
        "source_revision": identity.get("source_revision"),
        "harness_source_revision": harness_revision,
        "adaptive_events": events,
    })
    results.append({
        "run": label,
        "status": data.get("status"),
        "message": data.get("message"),
        "wall_seconds": data.get("wall_seconds"),
        "candidate_bytes": data.get("candidate", {}).get("bytes"),
        "main_metric": "UNMET/UNKNOWN (no accepted candidate; label fixture does not establish normalize.cjs criterion)",
        "tool_calls": "not recorded (request_metrics.tool_calls=null)",
        "input_tokens": data.get("token_usage", {}).get("input_tokens"),
        "output_tokens": data.get("token_usage", {}).get("output_tokens"),
        "prefill_seconds": perf.get("prefill_seconds"),
        "decode_seconds": perf.get("decode_seconds"),
        "rejected_streams": perf.get("rejected_streams", []),
        "adaptive_events": events,
    })

payload = {
    "generated_at": "2026-12-17",
    "scope": "skill_load.content-only EffGen experiment; no system/history/code observation compression",
    "conditions": conditions,
    "results": results,
}
open("/out/comparison-conditions.json", "w", encoding="utf-8").write(json.dumps(payload, ensure_ascii=False, indent=2))

lines = [
    "# EffGen prompt-compression experiment evidence",
    "",
    "Scope: one skill-body-only experiment. System prompt, history, and code observations were not compressed. This is an experimental log, not a product receipt.",
    "",
    "## Conditions (formal comparison rows)",
    "",
    "| Run | Temp | Seed | Steps | Timeout | Requested/initial max tokens | Adaptive | Context | EffGen | Image | Source |",
    "|---|---:|---:|---:|---:|---:|---|---:|---|---|---|",
]
for row in conditions:
    lines.append(
        "| {run} | {temperature} | {seed} | {step_limit} | {timeout_seconds} | "
        "{requested_max_tokens}/{initial_max_tokens} | {adaptive} | {context_window} | "
        "{effgen} | {image} / {digest}… | {source_revision} |".format(
            **row, digest=row["image_digest"][:18]
        )
    )
lines += [
    "",
    "The old-wrapper baseline is retained for diagnostic context only and is excluded from the formal denominator because it used the broken client-only timeout path. The formal adaptive row uses the corrected detached-container contract. The nonadaptive row is also a separate table and is not a valid formal comparison.",
    "",
    "## Results",
    "",
    "| Run | Status | Wall s | Candidate bytes | Main metric | Tool-call record | Input/output tokens | Prefill/decode s | Adaptive budget event |",
    "|---|---|---:|---:|---|---|---:|---:|---|",
]
for row in results:
    lines.append(
        "| {run} | {status} | {wall_seconds} | {candidate_bytes} | {main_metric} | "
        "{tool_calls} | {input_tokens}/{output_tokens} | {prefill_seconds}/{decode_seconds} | "
        "{adaptive_events} |".format(**row)
    )
lines += [
    "",
    "## Interpretation",
    "",
    "- The formal adaptive EffGen run received the same task, temperature, seed, step limit, timeout, requested max tokens, context window, and model, but the image/source identity differs as shown above; the harness image is therefore part of the treatment, not a hidden variable.",
    "- EffGen applied only to `skill_load.content`, with required-marker safety passing. The experimental before/after content and diff are stored in `effgen-content-diff.json` and `effgen-content-diff.patch`.",
    "- The ~4–5% compression is not evidence of no effect. The saved diff shows conservative simplification and also structural flattening (headings/code-block newlines); quality impact must be judged by a valid adaptive model run.",
    "- Neither adaptive run produced an accepted candidate, so the Phase-B normalize.cjs primary metric is not met. Tool-call counts are not emitted in request_metrics and are recorded as unavailable rather than inferred.",
    "- The formal run receipt was saved on TERM at the 600-second contract: supervision log records TERM at ~600.164s and receipt-write start ~32ms later.",
    "- No max_tokens treatment was mixed into this comparison. Budget redesign remains a separate experiment.",
]
open("/out/comparison-conditions.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
