"""Decision quality and CPU timing on an existing owner's sealed evaluation cases.

The gold index is supplied by the independent evaluator, never inferred from
teacher probabilities. This module does not authorize an evaluation/adoption.
"""
from __future__ import annotations

import math
import time
from .qwen_distillation import digest
from .decision_distillation import validate_row


def _probabilities(p, size):
    if (not isinstance(p, (tuple, list)) or len(p) != size
            or not all(type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1 for x in p)
            or not math.isclose(sum(p), 1., abs_tol=1e-5)):
        raise ValueError("DECISION_EVAL_PROBABILITY_INVALID")
    return p


def _argmax(p):
    best = max(p)
    indices = [i for i, v in enumerate(p) if abs(v - best) <= 1e-9]
    return indices[0] if len(indices) == 1 else None


def evaluate(*, cases, predictions, confidence_threshold, training_families,
             expected_cases_digest):
    """Exact sealed family-disjoint cases, hard gold and soft teacher metrics."""
    if (not isinstance(cases, list) or not cases or digest(cases) != expected_cases_digest
            or not isinstance(predictions, list) or len(cases) != len(predictions)
            or type(confidence_threshold) not in (int, float)
            or not math.isfinite(confidence_threshold) or not 0 <= confidence_threshold <= 1):
        raise ValueError("DECISION_EVAL_BINDING_INVALID")
    if not isinstance(training_families, (list, tuple, set)) or not all(
        isinstance(x, str) and x for x in training_families
    ):
        raise ValueError("DECISION_EVAL_FAMILY_INVALID")
    forbidden = set(training_families)
    seen = set()
    totals = {"cases": 0, "gold_cases": 0, "gold_correct": 0, "teacher_decisive": 0,
              "teacher_agreement": 0, "gold_accepted": 0, "gold_accepted_errors": 0,
              "abstained": 0, "critical_errors": 0}
    brier, nll, teacher_kl = [], [], []
    for case, p in zip(cases, predictions):
        if (not isinstance(case, dict) or set(case) != {"case_id", "family", "row", "gold_index", "critical"}
                or not isinstance(case["case_id"], str) or not case["case_id"]
                or case["case_id"] in seen or not isinstance(case["family"], str)
                or not case["family"] or case["family"] in forbidden
                or type(case["critical"]) is not bool):
            raise ValueError("DECISION_EVAL_FAMILY_OR_CASE_INVALID")
        seen.add(case["case_id"])
        row = validate_row(case["row"], training=True)
        n = len(row["options"])
        p = _probabilities(p, n)
        # Evaluate a normalized distribution; leave sealed predictions intact.
        p_total = math.fsum(p)
        p = [v / p_total for v in p]
        gold = case["gold_index"]
        if gold is not None and (type(gold) is not int or not 0 <= gold < n):
            raise ValueError("DECISION_EVAL_GOLD_INVALID")
        if case["critical"] and gold is None:
            raise ValueError("DECISION_EVAL_CRITICAL_GOLD_REQUIRED")
        # Match train-jev pack_targets without changing the original row/digest.
        target_total = math.fsum(row["target"])
        target = [v / target_total for v in row["target"]]
        guessed = _argmax(p)
        accepted = guessed is not None and max(p) >= confidence_threshold
        totals["cases"] += 1
        totals["abstained"] += int(not accepted)
        teacher = _argmax(target)
        if teacher is not None:
            totals["teacher_decisive"] += 1
            totals["teacher_agreement"] += int(guessed == teacher)
        teacher_kl.append(sum(t * (math.log(t) - math.log(max(v, 1e-12)))
                              for t, v in zip(target, p) if t > 0))
        if gold is not None:
            totals["gold_cases"] += 1
            totals["gold_correct"] += int(guessed == gold)
            if accepted:
                totals["gold_accepted"] += 1
                totals["gold_accepted_errors"] += int(guessed != gold)
                totals["critical_errors"] += int(case["critical"] and guessed != gold)
            brier.append(sum((v - int(i == gold))**2 for i, v in enumerate(p)))
            nll.append(-math.log(max(p[gold], 1e-12)))
    def ratio(a, b):
        return a / b if b else None
    return {**totals, "cases_digest": expected_cases_digest,
            "confidence_threshold": confidence_threshold,
            "gold_accuracy": ratio(totals["gold_correct"], totals["gold_cases"]),
            "teacher_agreement_rate": ratio(totals["teacher_agreement"], totals["teacher_decisive"]),
            "accepted_gold_error_rate": ratio(totals["gold_accepted_errors"], totals["gold_accepted"]),
            "coverage": 1 - totals["abstained"] / totals["cases"],
            "gold_brier": ratio(sum(brier), len(brier)),
            "gold_nll": ratio(sum(nll), len(nll)),
            "teacher_kl": sum(teacher_kl) / len(teacher_kl)}


def benchmark(*, predict, batches, fence, clock=time.perf_counter):
    """Measured batched call latency, not latency divided by decision count."""
    if not callable(predict) or not callable(fence) or not isinstance(batches, list) or not batches:
        raise ValueError("DECISION_BENCHMARK_INPUT_INVALID")
    measurements, results = [], []
    started = clock()
    for batch in batches:
        if not isinstance(batch, list) or not batch:
            raise ValueError("DECISION_BENCHMARK_BATCH_INVALID")
        rows = [validate_row(r, training=False) for r in batch]
        fence()
        t0 = clock()
        out = predict(rows)
        fence()
        elapsed = clock() - t0
        if not isinstance(out, list) or len(out) != len(rows) or not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("DECISION_BENCHMARK_RESULT_INVALID")
        for row, p in zip(rows, out):
            _probabilities(p, len(row["options"]))
        results.extend(out)
        measurements.append({"decisions": len(rows), "elapsed_ms": elapsed * 1000})
    wall = clock() - started
    if not math.isfinite(wall) or wall <= 0:
        raise ValueError("DECISION_BENCHMARK_CLOCK_INVALID")
    elapsed = sorted(v["elapsed_ms"] for v in measurements)
    return {"predictions": results, "batches": measurements,
            "request_p50_ms": elapsed[math.ceil(.5 * len(elapsed)) - 1],
            "request_p95_ms": elapsed[math.ceil(.95 * len(elapsed)) - 1],
            "decisions_per_second": len(results) / wall, "wall_seconds": wall}


def compare_inference_variants(*, lane, cases, confidence_threshold, training_families,
                               expected_cases_digest, batch_size=8):
    """Compare the same trained candidate and owner-supplied sealed cases.

    The caller owns the candidate identity, resource lease, and independent
    evaluation data. This function never issues adoption or data rights.
    Run the unmerged reference, then upstream merge, then CPU INT8 MLP on
    the SAME private model. No second resident model or repeated checkpoint load.
    """
    if type(batch_size) is not int or not 1<=batch_size<=16:
        raise ValueError("DECISION_EVAL_BATCH_SIZE_INVALID")
    if not isinstance(cases,list) or not cases or digest(cases)!=expected_cases_digest:
        raise ValueError("DECISION_EVAL_BINDING_INVALID")
    if lane.adapter_merged or lane.quantized_mlp_projections:
        raise ValueError("DECISION_EVAL_REFERENCE_REQUIRED")
    # Structural preflight only: do not run inference on family-overlapping
    # or malformed data. Uniform values are discarded, never a metric result.
    rows=[]
    for case in cases:
        if not isinstance(case,dict) or "row" not in case:
            raise ValueError("DECISION_EVAL_FAMILY_OR_CASE_INVALID")
        row=validate_row(case["row"],training=True)
        rows.append({k:row[k] for k in ("kind","state","question","options")})
    evaluate(cases=cases,predictions=[[1/len(r["options"])]*len(r["options"]) for r in rows],
             confidence_threshold=confidence_threshold,training_families=training_families,
             expected_cases_digest=expected_cases_digest)
    batches=[rows[i:i+batch_size] for i in range(0,len(rows),batch_size)]
    results={};reference=None
    for mode in ("unmerged","merged","int8_mlp"):
        lane.fence()
        conversion_start=time.perf_counter()
        if mode=="merged":lane.merge_adapter_for_inference()
        elif mode=="int8_mlp":lane.quantize_mlp_for_inference()
        conversion_ms=1000*(time.perf_counter()-conversion_start)
        # Warm the selected implementation outside the timed measurements;
        # same input and no label fields. Do not reuse warmed predictions.
        lane.predict(batches[0])
        measured=benchmark(predict=lambda batch:lane.predict(batch)["probabilities"],
                           batches=batches,fence=lane.fence)
        predictions=measured.pop("predictions")
        metrics=evaluate(cases=cases,predictions=predictions,confidence_threshold=confidence_threshold,
                         training_families=training_families,expected_cases_digest=expected_cases_digest)
        if reference is None:reference=predictions
        max_delta=max(abs(a-b) for p,q in zip(reference,predictions) for a,b in zip(p,q))
        changed=sum(_argmax(p)!=_argmax(q) for p,q in zip(reference,predictions))
        results[mode]={"metrics":metrics,"timing":measured,"conversion_ms":conversion_ms,
                       "max_abs_probability_delta":max_delta,"changed_decisions":changed}
        lane.fence()
    return {"scope":"INDEPENDENT_COMPARISON_NOT_ADOPTION","cases_digest":expected_cases_digest,
            "variants":results}
