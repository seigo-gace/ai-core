"""Decision projection from the existing authenticated SFT batch authority.

Only explicitly typed original decisions are reused. Natural-language answers
are not guessed into labels; missing labels remain eligible for ordinary SFT.
No new KB registration, original write, teacher call, or rights issuer.
"""
from __future__ import annotations
import json

from .qwen_distillation import MODEL, digest, is_teacher_derived, read_verified_batch
from .decision_distillation import validate_row


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("DECISION_DUPLICATE_JSON_KEY")
        obj[key] = value
    return obj


def _constant(value):
    raise ValueError("DECISION_NONFINITE_JSON")


def _object(text):
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(text, object_pairs_hook=_unique, parse_constant=_constant)
    except (ValueError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def explicit_decision(messages):
    """Recognize the exact typed two-turn input/output protocol only.

    A preceding system instruction or tool trace is not silently dropped.
    Soft targets and literal answers must be explicit and unambiguous.
    """
    if not isinstance(messages, list) or len(messages) != 2:
        return None
    if any(not isinstance(m, dict) or set(m) != {"role", "content"}
           or m["role"] != role for m, role in zip(messages, ("user", "assistant"))):
        return None
    query = _object(messages[0]["content"])
    if query is None or set(query) != {"kind", "state", "question", "options"}:
        return None
    validate_row(query, training=False)
    answer = _object(messages[1]["content"])
    if answer is None:
        return None
    if set(answer) == {"target"}:
        target = answer["target"]
    elif set(answer) == {"answer"}:
        value = answer["answer"]
        options = query["options"]
        if query["kind"] == "noul" and type(value) is bool:
            value = "true" if value else "false"
        elif query["kind"] == "score" and type(value) is int:
            value = str(value)
        if not isinstance(value, str) or value not in options:
            raise ValueError("DECISION_EXPLICIT_ANSWER_INVALID")
        target = [int(x == value) for x in options]
    else:
        return None
    return validate_row({**query, "target": target}, training=True)


def read_bound_decisions(*, read_job, read_authorized_verified_batch, packet_digest):
    """Reuse the existing trusted job/KB readers, including the live rights read.

    Returned projections are candidates for a decision job, not an authorization
    to run a second optimizer under an ordinary SFT approval. Original dataset
    digest is unchanged. The decision owner must bind the projection digest.
    """
    from .training_job import job_digest

    if not callable(read_job) or not callable(read_authorized_verified_batch):
        raise ValueError("DECISION_OWNER_READER_REQUIRED")
    job = read_job(packet_digest)
    if (not isinstance(job, dict) or job.get("packet_digest") != packet_digest
            or job_digest(job) != packet_digest):
        raise ValueError("DECISION_JOB_BINDING_INVALID")
    snapshot = json.loads(json.dumps(job, sort_keys=True, allow_nan=False))
    batch = read_authorized_verified_batch(snapshot)
    if (not isinstance(batch, dict)
            or any(batch.get(k) != snapshot.get(k) for k in
                   ("dataset_version", "dataset_digest", "rights_receipt_sha256"))
            or not isinstance(batch.get("rows"), list)):
        raise ValueError("DECISION_SOURCE_RIGHTS_BINDING_INVALID")
    version = snapshot["dataset_version"]
    normalized = read_verified_batch(lambda _: batch["rows"], version, MODEL)
    if digest(normalized) != snapshot["dataset_digest"] or len(normalized) != len(batch["rows"]):
        raise ValueError("DECISION_SOURCE_DIGEST_MISMATCH")
    decisions, skipped = project_rows(batch["rows"], normalized)
    if read_job(packet_digest) != snapshot:
        raise ValueError("DECISION_SOURCE_RIGHTS_CHANGED")
    return {"source_packet_digest": packet_digest, "dataset_version": version,
            "dataset_digest": snapshot["dataset_digest"],
            "rights_receipt_sha256": snapshot["rights_receipt_sha256"],
            "projection_digest": digest(decisions), "decisions": decisions,
            "skipped": skipped}


def project_rows(raw_rows, normalized):
    if len(raw_rows) != len(normalized):
        raise ValueError("DECISION_SOURCE_DIGEST_MISMATCH")
    decisions, skipped = [], []
    for raw, norm in zip(raw_rows, normalized):
        case_id, example_digest, messages = norm[:3]
        # Legacy/local or ambiguous labels are not promoted to teacher data.
        if not is_teacher_derived(raw):
            skipped.append({"case_id": case_id, "reason": "NOT_TEACHER_DERIVED"})
            continue
        row = explicit_decision(messages)
        if row is None:
            skipped.append({"case_id": case_id, "reason": "NO_EXPLICIT_TYPED_LABEL"})
            continue
        decisions.append({"case_id": case_id, "source_example_digest": example_digest,
                          "teacher_model": raw["teacher_model"], "row": row})
    return decisions, skipped
