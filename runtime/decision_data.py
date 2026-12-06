"""Decision projection from the existing authenticated SFT batch authority.

Only explicitly typed original decisions are reused. Natural-language answers
are not guessed into labels; missing labels remain eligible for ordinary SFT.
No new KB registration, original write, teacher call, or rights issuer.
"""
from __future__ import annotations
import json

from .qwen_distillation import MODEL, DIRECT_DECISION_SCHEMA, SARGEDEV_REPO, digest, is_teacher_derived, read_verified_batch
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


def public_decider_questions(original,filename):
    """Use the publisher's typed teacher answers without guessing labels.

    Inspired by Antares Labs hunch/scripts/build_v1_data.py (Apache-2.0).
    A reported teacher confidence is NOT a full probability distribution:
    the remaining probability is spread uniformly, as in Hunch. The
    original confidence and approximation type stay in source evidence.
    """
    import math
    if filename.endswith("/situations.jsonl"):
        state=original["situation"]
        questions=[{"type":"choice","instructions":original["question"],
                    "options":original["options"],"answer":original["answer"]}]
    else:
        state=original["state"];questions=original["questions"]
    if not isinstance(state,(str,dict,list)) or not isinstance(questions,list):
        raise ValueError("DECIDER_ORIGINAL_INVALID")
    for index,q in enumerate(questions):
        try:
            if q.get("teacher_ok") is False:
                yield index,None,"TEACHER_DISAGREED";continue
            kind=q["type"];instruction=q["instructions"];criteria=q.get("criteria")
            if not isinstance(instruction,str) or not instruction.strip():
                raise ValueError("DECIDER_QUESTION_INVALID")
            details=state
            if kind=="choice":
                if "options" in q:
                    options=q["options"];gold=q["answer"]
                    if type(gold) is not int or not 0<=gold<len(options):
                        raise ValueError("DECIDER_ANSWER_INVALID")
                else:
                    if not isinstance(criteria,dict) or q["answer"] not in criteria:
                        raise ValueError("DECIDER_ANSWER_INVALID")
                    keys=list(criteria);gold=keys.index(q["answer"])
                    options=keys
                    # Keep descriptions as original structured input, not
                    # lossy string interpolation or a new teacher answer.
                    details={"state":state,"candidate_descriptions":criteria}
            elif kind=="noul":
                if type(q["answer"]) is not bool:raise ValueError("DECIDER_ANSWER_INVALID")
                options=["false","true"];gold=int(q["answer"])
                if criteria is not None:details={"state":state,"criteria":criteria}
            elif kind=="score":
                if not isinstance(criteria,list) or not 2<=len(criteria)<=6 or type(q["answer"]) is not int or not 0<=q["answer"]<len(criteria):
                    yield index,None,"UNSUPPORTED_ORIGINAL_SCORE_SCALE";continue
                options=list("012345"[:len(criteria)]);gold=q["answer"];details={"state":state,"levels":criteria}
            else:
                yield index,None,"UNSUPPORTED_ORIGINAL_KIND";continue
            k=len(options)
            if not 2<=k<=16:
                yield index,None,"UNSUPPORTED_ORIGINAL_OPTION_COUNT";continue
            tp=q.get("teacher_p")
            if tp is None:
                target=[int(i==gold) for i in range(k)]
                provenance="hard_teacher_label"
            else:
                if type(tp) not in (int,float) or not math.isfinite(tp) or not 1/k<=tp<=1:
                    yield index,None,"INVALID_TEACHER_CONFIDENCE";continue
                target=[tp if i==gold else (1-tp)/(k-1) for i in range(k)]
                provenance="approximate_uniform_remainder"
            row=validate_row({"kind":kind,"state":details,"question":instruction,"options":options,"target":target},training=True)
            yield index,{"row":row,"label_index":gold,"teacher_probability":tp,"target_provenance":provenance},None
        except (KeyError,TypeError,ValueError,IndexError):
            yield index,None,"INVALID_ORIGINAL_DECISION"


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
        if raw.get("schema")==DIRECT_DECISION_SCHEMA:
            if raw["source_locator"]["repo"]==SARGEDEV_REPO:
                original=raw["original"]
                row=validate_row({k:original[k] for k in ("kind","state","question","options","target")},training=True)
                decisions.append({"case_id":case_id+":0","source_example_digest":example_digest,
                                  "teacher_model":raw["teacher_model"],"row":row,"source_question_index":0,
                                  "target_provenance":"original_full_distribution"})
                continue
            for index,item,reason in public_decider_questions(raw["original"],raw["source_locator"]["file"]):
                cid=case_id+":"+str(index)
                if item is None:
                    skipped.append({"case_id":cid,"reason":reason})
                else:
                    decisions.append({"case_id":cid,"source_example_digest":example_digest,
                                      "teacher_model":raw["teacher_model"],"row":item["row"],
                                      "source_question_index":index,"teacher_probability":item["teacher_probability"],
                                      "target_provenance":item["target_provenance"]})
            continue
        row = explicit_decision(messages)
        if row is None:
            skipped.append({"case_id": case_id, "reason": "NO_EXPLICIT_TYPED_LABEL"})
            continue
        decisions.append({"case_id": case_id, "source_example_digest": example_digest,
                          "teacher_model": raw["teacher_model"], "row": row})
    return decisions, skipped
