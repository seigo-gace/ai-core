#!/usr/bin/env python3
"""Legacy Granite single-model, two-client completion/metrics smoke.

Run only inside the existing Gate after an admitted idle-host preflight.
Concurrent client submissions and window aggregate metrics do NOT establish
simultaneous physical inference, current-request metric attribution, or E09.
Never output model response text, keys or private request metadata.
"""
import concurrent.futures
import json
import os
import time
import urllib.error
import urllib.request

KEY = os.environ["AI_CORE_API_KEY"]
ROOT = "http://127.0.0.1:18181"
METRICS_ROOT = "http://127.0.0.1:18184"
HEADERS = {"Authorization": "Bearer " + KEY}
LEGACY_MODEL = "/models/granite-4.2-8b-Q4_K_M.gguf"


def evidence_scope(offered_requests=None):
    # Keep the old smoke identifier for readers, but distinguish it from any
    # formal acceptance and never promote queue/HTTP overlap to generation.
    return {
        "acceptance": "AI_CORE_ACTUAL_SHARED_ADMISSION_WITH_METRICS",
        "acceptance_scope": "LEGACY_SINGLE_MODEL_TWO_CLIENT_COMPLETION",
        "offered_requests": offered_requests,
        "distinct_model_count": (1 if offered_requests else 0) if offered_requests is not None else None,
        "configured_target_model_count": 1,
        "physical_overlap_status": "NOT_MEASURED",
        "e09_status": "NOT_EVALUATED",
        "formal_acceptance_claimed": False,
        "metrics_attribution": "WINDOW_AGGREGATES_ONLY",
    }


def refuse(reason):
    print(json.dumps({**evidence_scope(0), "result": "FAIL", "error_code": reason},
                     separators=(",", ":")), flush=True)
    return 2


def read_status(path, base=None):
    with query(METRICS_ROOT if base is None else base, path, timeout=10) as r:
        return json.load(r)


def idle_readback(state, resources):
    active = state.get("active")
    resource_active = resources.get("active")
    return (isinstance(active, dict) and "granite" in active
            and all(type(v) is int and v == 0 for v in active.values())
            and isinstance(resource_active,dict) and resource_active == active
            and all(type(v) is int and v == 0 for v in resource_active.values())
            and state.get("handoff", False) is None
            and state.get("recovery_pending") == []
            and resources.get("recovery_pending") == []
            and resources.get("transitioning") == []
            and type(resources.get("queued")) is int and resources["queued"] == 0
            and type(resources.get("admission_inflight")) is int and resources["admission_inflight"] == 0)


def count_window(value):
    """Validate complete current bounded counters without inventing identity."""
    if value.get("persistence") != "READY":
        return None
    capacity, total = value.get("window_capacity"), value.get("window_completed")
    rows = value.get("model_metrics")
    if (type(capacity) is not int or capacity < 1 or type(total) is not int
            or not 0 <= total <= capacity or not isinstance(rows, dict)
            or "granite" not in rows):
        return None
    counts = {}
    for model,row in rows.items():
        if not isinstance(row,dict):
            return None
        completed, success, failed = (row.get(k) for k in ("completed","success","failed"))
        if (any(type(v) is not int or v < 0 for v in (completed,success,failed))
                or completed != success + failed):
            return None
        counts[model] = (completed,success,failed)
    if sum(row[0] for row in counts.values()) != total:
        return None
    return capacity,total,counts


def smoke_delta(before, after):
    a,b = count_window(before),count_window(after)
    if a is None or b is None or a[0] != b[0] or a[1] + 2 != b[1] or set(a[2]) != set(b[2]):
        return False
    # Exact, no rollover, unrelated samples or stale cumulative successes.
    # Even this is window-level counts, NOT per-request correlated metrics.
    for model, old in a[2].items():
        expected = (old[0]+2,old[1]+2,old[2]) if model=="granite" else old
        if b[2][model] != expected:
            return False
    return True


def query(base, path, payload=None, client=None, timeout=240):
    headers = dict(HEADERS)
    if client:
        headers["X-AI-Core-Client"] = client
        headers["X-AI-Core-Wait-Ms"] = "30000"
    body = None
    if payload is not None:
        body = json.dumps(payload, separators=(",", ":")).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(base + path, data=body, headers=headers)
    return urllib.request.urlopen(req, timeout=timeout)


def snapshot():
    with query(METRICS_ROOT, "/internal/metrics/status", timeout=10) as r:
        return json.load(r)


def run_one(client, model, stream):
    started = time.monotonic()
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 128,
        "stream": stream,
        "messages": [{"role": "user", "content":
            "Reply with the result of two plus two as one number."}],
    }
    try:
        with query(ROOT, "/v1/chat/completions", payload, client) as r:
            if r.status != 200:
                return {"ok": False, "http": r.status, "client": client}
            if stream:
                done = False
                stopped = False
                parts = []
                for line in r:
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        if done or not stopped:
                            return {"ok": False, "error": "INVALID_TERMINAL"}
                        done = True
                        continue
                    if done:
                        return {"ok": False, "error": "POST_TERMINAL_CONTENT"}
                    try:
                        item = json.loads(data)
                    except (ValueError, UnicodeDecodeError):
                        return {"ok": False, "error": "MALFORMED_SSE"}
                    if not isinstance(item,dict) or "error" in item or not isinstance(item.get("choices"),list):
                        return {"ok": False, "error": "INVALID_SSE"}
                    choices=item["choices"]
                    if len(choices)>1 or (stopped and choices):
                        return {"ok": False, "error": "INVALID_SSE"}
                    for choice in choices:
                        if not isinstance(choice,dict) or not isinstance(choice.get("delta"),dict):
                            return {"ok": False, "error": "INVALID_SSE"}
                        content=choice["delta"].get("content")
                        if content is not None:
                            if not isinstance(content,str):
                                return {"ok": False, "error": "INVALID_SSE"}
                            parts.append(content)
                        if choice.get("finish_reason") is not None:
                            if choice["finish_reason"] != "stop":
                                return {"ok": False, "error": "INVALID_TERMINAL"}
                            stopped=True
                ok = done and stopped and "".join(parts).strip() == "4"
                tokens = None
            else:
                data = json.load(r)
                choices = data.get("choices", [])
                content = choices[0].get("message", {}).get("content") if len(choices)==1 and isinstance(choices[0],dict) else None
                ok = isinstance(content,str) and content.strip()=="4" and choices[0].get("finish_reason")=="stop"
                tokens = data.get("usage", {}).get("completion_tokens")
            return {"ok": ok, "client": client, "stream": stream,
                    "elapsed_ms": int((time.monotonic()-started)*1000),
                    "tokens": tokens}
    except urllib.error.HTTPError as exc:
        code = None
        try:
            payload = json.loads(exc.read(2048))
            field = payload.get("error", {}).get("code")
            if isinstance(field, str) and len(field) <= 48 and all(
                    c.isupper() or c.isdigit() or c == "_" for c in field):
                code = field
        except (ValueError, TypeError):
            pass
        return {"ok": False, "client": client, "stream": stream,
                "http": exc.code, "error_code": code}
    except (OSError, ValueError) as exc:
        return {"ok": False, "client": client, "stream": stream,
                "error_type": type(exc).__name__}


def main():
    with query(ROOT, "/v1/models", timeout=10) as r:
        models = json.load(r)["data"]
    if (len(models) != 1 or models[0].get("id") != LEGACY_MODEL
            or read_status("/health",ROOT).get("gate_model") != "granite"):
        return refuse("MODEL_CATALOGUE_CHANGED")
    state = read_status("/internal/handoff/status")
    resources = read_status("/internal/resources/status")
    if not idle_readback(state,resources):
        return refuse("NOT_QUIESCENT_PREPARATION_BLOCKED")
    warmed = None
    if "granite" not in state["resident"]:
        # A bounded 30s wait cannot outlast a 35s cold model load.
        # Prepare a ready model once, then test actual concurrent leases.
        warmed = run_one("core-acceptance-prewarm", models[0]["id"], False)
        if not warmed.get("ok") or not idle_readback(read_status("/internal/handoff/status"),
                                                     read_status("/internal/resources/status")):
            return refuse("PREWARM_OR_QUIESCENCE_UNVERIFIED")
    before = snapshot()
    counts = count_window(before)
    if counts is None or counts[1]+2>counts[0]:
        return refuse("METRIC_WINDOW_UNAVAILABLE_OR_ROLLOVER")
    t = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        a = executor.submit(run_one, "core-acceptance-a", models[0]["id"], False)
        b = executor.submit(run_one, "core-acceptance-b", models[0]["id"], True)
        results = [a.result(timeout=245), b.result(timeout=245)]
    after = snapshot()
    stats = after["model_metrics"]["granite"]
    passed = (all(r.get("ok") is True for r in results)
              and idle_readback(read_status("/internal/handoff/status"),
                                read_status("/internal/resources/status"))
              and smoke_delta(before,after)
              and stats["stream_first_token_ms_p50"] is not None
              and stats["latency_ms_p95"] is not None
              and after["persistence"] == "READY")
    print(json.dumps({
        **evidence_scope(len(results)),
        "result": "PASS" if passed else "FAIL",
        "clients": len(results),
        "prewarmed": warmed,
        "responses": results,
        "elapsed_ms": int((time.monotonic()-t)*1000),
        "samples_before": before["window_completed"],
        "samples_after": after["window_completed"],
        "granite_stats": stats,
        "persistence": after["persistence"],
    }, separators=(",", ":")), flush=True)
    return 0 if passed else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({**evidence_scope(), "result": "FAIL",
                          "error_type": type(exc).__name__}))
        raise SystemExit(3)
