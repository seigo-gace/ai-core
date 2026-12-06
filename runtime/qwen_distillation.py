"""Offline text-only Qwen3.5-4B LoRA trainer. No service or CLI.

The owning application must inject its authenticated KB reader, which returns
only independently accepted, currently authorized teacher examples. A raw
candidate or caller-supplied rights dict is never an authorization. That
reader is NOT_CONNECTED in the current deployment. Do not call this backend
from a public request. Host resource admission remains the owner's duty.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import resource
import re
import shutil
import stat
import tempfile

MODEL = "Qwen/Qwen3.5-4B"
CODER_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
CODER_REVISION = "c03e6d358207e414f1eca0bb1891e29f1db0e242"
TEACHER = "deepseek/deepseek-v4.1-flash-1017"
LOCAL_VERIFIED_PROVENANCE = "local_independently_verified"
SCHEMA = "debugai.teacher-training-candidate/v1"
FORMAT_SCHEMA = "debugai.teacher-training-candidate/v2"
END = "<|im_end|>"
HASH = re.compile(r"[0-9a-f]{64}\Z")
REV = re.compile(r"[0-9a-f]{40}\Z")


class DistillationError(ValueError):
    pass


def require(condition, code):
    if not condition:
        raise DistillationError(code)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


NATIVE_LEGACY_SEQUENCE_LIMIT = 8192
NATIVE_CHUNKED_POSITIONS = 128


def native_context_limit(root, hashes):
    """Read only the pinned model config; never infer context from tokenizer sentinels."""
    path = Path(root) / "config.json"
    require(isinstance(hashes, dict) and isinstance(hashes.get("config.json"), str)
            and path.is_file() and not path.is_symlink()
            and file_digest(path) == hashes["config.json"],
            "DISTILLATION_CHECKPOINT_HASH_MISMATCH")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    limit = cfg.get("text_config", {}).get("max_position_embeddings")
    require(cfg.get("model_type") == "qwen3_5" and type(limit) is int
            and limit >= NATIVE_LEGACY_SEQUENCE_LIMIT,
            "DISTILLATION_NATIVE_CONTEXT_INVALID")
    return limit


PUBLIC_TEACHER_PROVENANCE = "public_teacher_original_verified"
DIRECT_NATIVE_SCHEMA = "gace.direct-native-teacher-pair/v1"
DIRECT_TRAJECTORY_SCHEMA = "gace.direct-native-teacher-trajectory/v1"
DIRECT_DECISION_SCHEMA = "gace.direct-public-decision/v1"
DIRECT_SCHEMAS = (DIRECT_NATIVE_SCHEMA,DIRECT_TRAJECTORY_SCHEMA,DIRECT_DECISION_SCHEMA)
DECIDER_REVISION = "b44b4c9880a67291206499b86aac89004850134a"
DECIDER_FILES = {"teacher_data/"+name+".jsonl" for name in ("commands","custom_questions","routing_messages","routing_terse","situations")}
# SargeDev/jev-distill-corpus-v3 (Apache-2.0), publisher-pinned original train split.
# https://huggingface.co/datasets/SargeDev/jev-distill-corpus-v3
SARGEDEV_REPO="SargeDev/jev-distill-corpus-v3"
SARGEDEV_REVISION="75111a13a8455032f0435050bfc7e0c9026ecfe8"
SARGEDEV_TRAIN_SHA256="71e3ac5080e7da7d80d0dc867e3b4ac0307e1c3eb2c0843d578417f8510af9d6"
SARGEDEV_ROWS=655806
SARGEDEV_TEACHERS={"yuri_v3":"Jev/1.13","yuri_v1":"SargeDev/yuri_v1-32B-unspecified",
                   "openjev_v2":"ZefanCai/Open-Jev-v2-unspecified"}
DIRECT_NATIVE_SCOPE = "DIRECT_ORIGINAL_TEACHER"
PUBLIC_PAIR_SOURCES = {
    "Banaxi-Tech/Deepseek-V4-Reasoning-Code-2500": ("4fe95cc9ffb21c820d22f162f94c232d57e48a62", "train.csv"),
    "Jackrong/DeepSeek-V4-Distill-8000x": ("25f6ba88065a5add3c34a36b2eb43f55ff709b6f", "data/train.jsonl"),
    "biscet/CodeThinker-DeepSeek-Agentic": ("4ee67ef1dae0bd32de0eb3d7a15c1cdacd345783", "jsonl/sft/train.jsonl.gz"),
}


def is_public_teacher_pair(row):
    source = row.get("native_source")
    model = row.get("teacher_model")
    return (row.get("schema") == FORMAT_SCHEMA and row.get("provenance") == PUBLIC_TEACHER_PROVENANCE
            and isinstance(source, dict) and set(source) == {"repo", "revision", "file", "file_sha256", "row_index", "source_row_sha256", "split"}
            and isinstance(source.get("repo"), str) and PUBLIC_PAIR_SOURCES.get(source["repo"]) == (source["revision"], source["file"])
            and source["split"] == "train" and type(source["row_index"]) is int and source["row_index"] >= 0
            and all(isinstance(source[k], str) and HASH.fullmatch(source[k]) for k in ("file_sha256", "source_row_sha256"))
            and isinstance(model, str) and bool(re.search(r"(?:^|[/._-])deepseek(?:$|[/._-])", model, re.I)))


def validate_direct_public_decision(row,model_id):
    # A source-bound teacher decision, NOT a DeepSeek generation or SFT row.
    fields={"schema","dataset_version","student_model","source_locator","teacher_model","messages","original"}
    require(isinstance(row,dict) and set(row)==fields and row["schema"]==DIRECT_DECISION_SCHEMA
            and row["student_model"]==model_id==MODEL
            and row["dataset_version"].startswith("direct-native-decision-"),
            "DISTILLATION_DECISION_SOURCE_INVALID")
    source=row["source_locator"]
    require(isinstance(source,dict) and set(source)=={"repo","revision","file","file_sha256","row_index","source_row_sha256","split"}
            and source["split"]=="train"
            and type(source["row_index"]) is int and source["row_index"]>=0
            and all(isinstance(source[k],str) and HASH.fullmatch(source[k]) for k in ("file_sha256","source_row_sha256"))
            and isinstance(row["original"],dict) and digest(row["original"])==source["source_row_sha256"],
            "DISTILLATION_DECISION_SOURCE_INVALID")
    original=row["original"]
    if source["repo"]==SARGEDEV_REPO:
        require(source["revision"]==SARGEDEV_REVISION and source["file"]=="train.jsonl"
                and source["file_sha256"]==SARGEDEV_TRAIN_SHA256 and source["row_index"]<SARGEDEV_ROWS
                and {"id","kind","options","target","state","question","domain","family","source"}<=set(original)
                and isinstance(original["source"],str) and original["source"] in SARGEDEV_TEACHERS
                and row["teacher_model"]==SARGEDEV_TEACHERS[original["source"]],
                "DISTILLATION_DECISION_SOURCE_INVALID")
        expected=[{"role":"user","content":json.dumps({k:original[k] for k in ("kind","state","question","options")},sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False)},
                  {"role":"assistant","content":json.dumps({"target":original["target"]},sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False)}]
        require(row["messages"]==expected,"DISTILLATION_DECISION_SOURCE_INVALID")
    else:
        require(source["repo"]=="Mapika/decider" and source["revision"]==DECIDER_REVISION
                and source["file"] in DECIDER_FILES and row["teacher_model"]=="Qwen/Qwen3.5-27B",
                "DISTILLATION_DECISION_SOURCE_INVALID")
    m=row["messages"]
    require(isinstance(m,list) and len(m)==2 and all(isinstance(v,dict) and set(v)=={"role","content"}
            and v["role"]==role and isinstance(v["content"],str) and v["content"].strip()
            for v,role in zip(m,("user","assistant"))),"DISTILLATION_DECISION_SOURCE_INVALID")
    return "native-"+digest(source),digest(row),m,{"direct_original":True,"decision_only":True,"model_id":model_id}


def validate_direct_native_pair(row,model_id):
    """Source-bound original teacher answer, not a registered/verified KB asset.
    The existing authenticated job reader owns source authorization.
    """
    if isinstance(row,dict) and row.get("schema")==DIRECT_DECISION_SCHEMA:
        return validate_direct_public_decision(row,model_id)
    fields={"schema","dataset_version","student_model","source_locator","teacher_model","messages"}
    trajectory=isinstance(row,dict) and row.get("schema")==DIRECT_TRAJECTORY_SCHEMA
    require(isinstance(row,dict) and set(row)==(fields|{"completion_start"} if trajectory else fields) and row["schema"] in DIRECT_SCHEMAS
            and model_id in (MODEL,CODER_MODEL) and row["student_model"]==model_id
            and isinstance(row["dataset_version"],str) and row["dataset_version"].startswith("direct-native-"),
            "DISTILLATION_DIRECT_NATIVE_INVALID")
    # Reuse exact source/teacher identity validation without manufacturing
    # an independent-verification receipt or KB asset.
    source=row["source_locator"]
    require(is_public_teacher_pair({"schema":FORMAT_SCHEMA,"provenance":PUBLIC_TEACHER_PROVENANCE,
                "native_source":source,"teacher_model":row["teacher_model"]}),
            "DISTILLATION_DIRECT_NATIVE_SOURCE_INVALID")
    m=row["messages"]
    if trajectory:
        require(source["repo"]=="biscet/CodeThinker-DeepSeek-Agentic" and isinstance(m,list) and
                type(row["completion_start"]) is int and 1<=row["completion_start"]==len(m)-1 and
                all(isinstance(v,dict) and set(v)=={"role","content","name","reasoning_content","tool_call_id","tool_calls"}
                    and v["role"] in ("system","user","assistant","tool") for v in m)
                and m[-1]["role"]=="assistant","DISTILLATION_DIRECT_TRAJECTORY_INVALID")
        # Validate JSON without changing any field value. Historical calls are
        # training text, not executable tools or new authorization.
        digest(m)
        return "native-"+digest(source),digest(row),m,{"targets":[len(m)-1],
                 "direct_original":True,"trajectory_completion_start":row["completion_start"],"model_id":model_id}
    require(source["repo"]!="biscet/CodeThinker-DeepSeek-Agentic","DISTILLATION_NATIVE_PAIR_INVALID")
    require(isinstance(m,list) and len(m)==2 and all(
        isinstance(v,dict) and set(v)=={"role","content"} and v["role"]==role
        and isinstance(v["content"],str) and v["content"].strip()
        for v,role in zip(m,("user","assistant"))),"DISTILLATION_NATIVE_PAIR_INVALID")
    return "native-"+digest(source),digest(row),m,{"targets":[1],"native_pair":True,
             "direct_original":True,"model_id":model_id}


def is_teacher_derived(row):
    if row.get("schema") in DIRECT_SCHEMAS:
        validate_direct_native_pair(row,row.get("student_model"))
        return True
    return ((row.get("teacher_model") == TEACHER and row.get("provenance") not in
             (LOCAL_VERIFIED_PROVENANCE, PUBLIC_TEACHER_PROVENANCE)) or is_public_teacher_pair(row))


def validate_native_teacher_pair(row, model_id):
    # The authenticated KB reader independently binds the exact local row and
    # owns rights/verification. This function is only the trainer contract.
    require(is_public_teacher_pair(row) and model_id in (MODEL, CODER_MODEL)
            and row.get("student_model") == model_id and row.get("dataset_split") == "sft"
            and row.get("record_kind") == "NATIVE_TEACHER_PAIR", "DISTILLATION_NATIVE_SOURCE_INVALID")
    for name in ("case_id", "scenario_group", "source_asset_id", "dataset_version", "rights_decision_ref"):
        require(isinstance(row.get(name), str) and bool(row[name].strip()), "DISTILLATION_FORMAT_PROVENANCE_INVALID")
    for name in ("source_sha256", "tokenizer_sha256", "template_sha256", "verifier_digest"):
        require(isinstance(row.get(name), str) and HASH.fullmatch(row[name]), "DISTILLATION_FORMAT_PROVENANCE_INVALID")
    require(isinstance(row.get("base_revision"), str) and REV.fullmatch(row["base_revision"])
            and (model_id != CODER_MODEL or row["base_revision"] == CODER_REVISION)
            and row.get("purpose") in (tuple("G"+str(i) for i in range(1,8)) if model_id==MODEL
                  else tuple("C"+str(i) for i in range(1,7))), "DISTILLATION_FORMAT_PROVENANCE_INVALID")
    m = row.get("messages")
    require(isinstance(m, list) and len(m) == 2 and all(
        isinstance(v, dict) and set(v) == {"role", "content"} and v["role"] == role
        and isinstance(v["content"], str) and v["content"].strip()
        for v, role in zip(m, ("user", "assistant"))), "DISTILLATION_NATIVE_PAIR_INVALID")
    require(row.get("assistant_targets") == [1] and row.get("prompt_digest") == digest(m[:1])
            and row.get("output_digest") == digest(m[1:])
            and row.get("example_digest") == digest({k:v for k,v in row.items() if k != "example_digest"}),
            "DISTILLATION_FORMAT_HASH_MISMATCH")
    return row["case_id"], row["example_digest"], m, {
        "targets": [1], "native_pair": True, "model_id": model_id,
        "base_revision": row["base_revision"], "tokenizer_sha256": row["tokenizer_sha256"],
        "template_sha256": row["template_sha256"]}


def validate_text_format(row,model_id=MODEL):
    """Normalize text formats only; never grant learning or transmission rights."""
    if row.get("provenance") == PUBLIC_TEACHER_PROVENANCE:
        return validate_native_teacher_pair(row, model_id)
    kind = row.get("record_kind")
    require(kind in ("NATURAL_DIALOGUE", "MULTI_TURN", "RECOVERY", "CODE_PATCH", "TOOL_TRAJECTORY", "COOPERATION"),
            "DISTILLATION_FORMAT_UNSUPPORTED")
    # Independent local verification is not teacher generation. Accept the
    # explicit local provenance only through the existing authenticated KB
    # reader; this format check does not itself authenticate the verifier.
    local = row.get("provenance") == LOCAL_VERIFIED_PROVENANCE
    origin_ok = ("teacher_model" in row and row["teacher_model"] is None) if local else row.get("teacher_model") == TEACHER
    require(model_id in (MODEL,CODER_MODEL) and row.get("student_model") == model_id and origin_ok
            and row.get("dataset_split") == ("recovery" if kind == "RECOVERY" else "sft"),
            "DISTILLATION_FORMAT_MODEL_SPLIT_INVALID")
    for name in ("case_id", "scenario_group", "source_asset_id", "dataset_version",
                 "rights_decision_ref", "provenance"):
        require(isinstance(row.get(name), str) and row[name].strip(),
                "DISTILLATION_FORMAT_PROVENANCE_INVALID")
    for name in ("source_sha256", "tokenizer_sha256", "template_sha256",
                 "attempt_digest", "candidate_digest", "test_digest",
                 "evidence_digest", "verifier_digest"):
        require(isinstance(row.get(name), str) and HASH.fullmatch(row[name]),
                "DISTILLATION_FORMAT_PROVENANCE_INVALID")
    require(isinstance(row.get("base_revision"), str) and REV.fullmatch(row["base_revision"])
            and row.get("purpose") in (tuple("G"+str(n) for n in range(1,8)) if model_id==MODEL else tuple("C"+str(n) for n in range(1,7)))+("cooperation",),
            "DISTILLATION_FORMAT_PROVENANCE_INVALID")
    extra={}
    if model_id==CODER_MODEL:
        require(row["base_revision"]==CODER_REVISION,"DISTILLATION_CODER_REVISION_INVALID")
        extra["model_id"]=model_id
    if kind=="COOPERATION":
        require(row["purpose"]=="cooperation" and isinstance(row.get("handoff_lineage"),str) and
                HASH.fullmatch(row["handoff_lineage"]),"DISTILLATION_COOPERATION_LINEAGE_INVALID")
        extra["handoff_lineage"]=row["handoff_lineage"]
    m, targets = row.get("messages"), row.get("assistant_targets")
    if kind == "TOOL_TRAJECTORY":
        case,sha,messages,meta=validate_tool_trajectory(row)
        return case,sha,messages,{**meta,**extra}
    require(isinstance(m,list) and len(m)>=3 and len(m)%2==1 and
            all(isinstance(v,dict) and set(v)=={"role","content"} and
                v["role"]==("system" if i==0 else "user" if i%2 else "assistant") and
                isinstance(v["content"],str) and v["content"].strip()
                for i,v in enumerate(m)), "DISTILLATION_MESSAGES_INVALID")
    require(not any(re.search(r"<\|[^\n]*?\|>|</?(?:think|tool_call|tool_response)>",v["content"]) for v in m),
            "DISTILLATION_TEMPLATE_CONTROL_INVALID")
    require(isinstance(targets,list) and targets and all(type(i) is int and
            2<=i<len(m) and i%2==0 for i in targets) and targets==sorted(set(targets))
            and targets[-1]==len(m)-1, "DISTILLATION_ASSISTANT_TARGET_INVALID")
    require((kind not in ("NATURAL_DIALOGUE","CODE_PATCH") or len(m)==3) and
            (kind!="MULTI_TURN" or len(m)>=5) and
            (kind!="RECOVERY" or len(m)>=5 or (row["provenance"]=="case_teacher_direct_verified" and len(m)==3 and not local)) and
            (kind!="RECOVERY" or targets==[len(m)-1]), "DISTILLATION_FORMAT_TURNS_INVALID")
    require(row.get("prompt_digest")==digest([v for i,v in enumerate(m) if i not in targets])
            and row.get("output_digest")==digest([m[i] for i in targets])
            and row.get("example_digest")==digest({k:v for k,v in row.items() if k!="example_digest"}),
            "DISTILLATION_FORMAT_HASH_MISMATCH")
    return (row["case_id"],row["example_digest"],m,
            {"targets":targets,"base_revision":row["base_revision"],
             "tokenizer_sha256":row["tokenizer_sha256"],"template_sha256":row["template_sha256"],**extra})


TOOL_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,63}\Z")
CALL_IDENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}\Z")
CONTROL = re.compile(r"<\|[^\n]*?\|>|</?(?:think|tool_call|tool_response|tools|function|parameter)(?:[\s=>]|$)", re.I)


def _tool_safe(value):
    if isinstance(value, str):
        require(not CONTROL.search(value), "DISTILLATION_TEMPLATE_CONTROL_INVALID")
    elif isinstance(value, dict):
        for k, v in value.items():
            require(isinstance(k, str), "DISTILLATION_TOOL_JSON_INVALID")
            _tool_safe(k)
            _tool_safe(v)
    elif isinstance(value, list):
        for v in value:
            _tool_safe(v)
    else:
        require(value is None or type(value) in (bool, int) or (type(value) is float and math.isfinite(value)), "DISTILLATION_TOOL_JSON_INVALID")


def validate_tool_trajectory(row):
    # These are structural bindings, NOT an authority grant. The same trusted
    # KB reader must resolve the actual rights, tool authorization and receipts.
    from jsonschema import Draft202012Validator, exceptions
    m, targets, tools, receipts = (row.get(k) for k in
        ("messages", "assistant_targets", "tools", "tool_receipts"))
    require(isinstance(m,list) and len(m)>=5 and isinstance(tools,list) and tools
            and isinstance(receipts,list) and receipts,
            "DISTILLATION_TOOL_TRAJECTORY_INVALID")
    _tool_safe([m,tools,receipts])
    definitions={}
    for tool in tools:
        require(isinstance(tool,dict) and set(tool)=={"type","function"} and tool["type"]=="function"
                and isinstance(tool["function"],dict), "DISTILLATION_TOOL_SCHEMA_INVALID")
        f=tool["function"]
        require(set(f)=={"name","description","parameters"} and isinstance(f["name"],str)
                and TOOL_IDENT.fullmatch(f["name"]) and f["name"] not in definitions
                and isinstance(f["description"],str) and f["description"].strip()
                and isinstance(f["parameters"],dict) and f["parameters"].get("type")=="object",
                "DISTILLATION_TOOL_SCHEMA_INVALID")
        def no_refs(node):
            if isinstance(node,dict):
                require(not any(k in node for k in ("$ref","$dynamicRef","$recursiveRef")),
                        "DISTILLATION_TOOL_SCHEMA_EXTERNAL_REF_DENIED")
                for v in node.values(): no_refs(v)
            elif isinstance(node,list):
                for v in node: no_refs(v)
        no_refs(f["parameters"])
        try: Draft202012Validator.check_schema(f["parameters"])
        except exceptions.SchemaError as exc:
            raise DistillationError("DISTILLATION_TOOL_SCHEMA_INVALID") from exc
        definitions[f["name"]]=f
    require(isinstance(targets,list) and targets and all(type(i) is int and 2<=i<len(m) for i in targets)
            and targets==sorted(set(targets)) and targets[-1]==len(m)-1,
            "DISTILLATION_ASSISTANT_TARGET_INVALID")
    pending=[]; seen=set(); verified=[]; assistants=[]; state="system"
    for i, msg in enumerate(m):
        require(isinstance(msg,dict) and isinstance(msg.get("content"),str),
                "DISTILLATION_MESSAGES_INVALID")
        role=msg.get("role")
        if state=="system" or state=="user":
            require(role==state and set(msg)=={"role","content"} and msg["content"].strip(),
                    "DISTILLATION_TOOL_ORDER_INVALID")
            state="user" if role=="system" else "assistant"
        elif state=="assistant":
            require(role=="assistant", "DISTILLATION_TOOL_ORDER_INVALID")
            assistants.append(i)
            if "tool_calls" in msg:
                require(set(msg)=={"role","content","tool_calls"} and msg["content"]==""
                        and isinstance(msg["tool_calls"],list) and msg["tool_calls"],
                        "DISTILLATION_TOOL_CALL_INVALID")
                for c in msg["tool_calls"]:
                    require(isinstance(c,dict) and set(c)=={"id","type","function"}
                            and isinstance(c["id"],str) and CALL_IDENT.fullmatch(c["id"])
                            and c["id"] not in seen and c["type"]=="function"
                            and isinstance(c["function"],dict) and set(c["function"])=={"name","arguments"},
                            "DISTILLATION_TOOL_CALL_INVALID")
                    f=c["function"]
                    require(isinstance(f["name"],str) and f["name"] in definitions
                            and isinstance(f["arguments"],dict), "DISTILLATION_TOOL_CALL_INVALID")
                    require(all(isinstance(k,str) and TOOL_IDENT.fullmatch(k) for k in f["arguments"]),
                            "DISTILLATION_TOOL_CALL_INVALID")
                    try: Draft202012Validator(definitions[f["name"]]["parameters"]).validate(f["arguments"])
                    except exceptions.ValidationError as exc:
                        raise DistillationError("DISTILLATION_TOOL_ARGUMENTS_INVALID") from exc
                    seen.add(c["id"]); pending.append(c)
                state="tool"
            else:
                require(set(msg)=={"role","content"} and msg["content"].strip(),
                        "DISTILLATION_MESSAGES_INVALID")
                state="user"
        else:
            require(role=="tool" and set(msg)=={"role","content","name","tool_call_id"}
                    and msg["content"].strip() and pending,
                    "DISTILLATION_TOOL_ORDER_INVALID")
            c=pending.pop(0)
            require(msg["tool_call_id"]==c["id"] and msg["name"]==c["function"]["name"],
                    "DISTILLATION_TOOL_RESULT_BINDING_INVALID")
            verified.append({"call_id":c["id"],"call_digest":digest(c),
                "result_digest":digest(msg),"schema_digest":digest(definitions[msg["name"]])})
            if not pending: state="assistant"
    require(state=="user" and not pending and verified and set(targets)<=set(assistants)
            and all("tool_calls" not in m[i] for i in targets if i==len(m)-1),
            "DISTILLATION_TOOL_ORDER_INVALID")
    require(len(receipts)==len(verified),"DISTILLATION_TOOL_RECEIPT_INVALID")
    for actual, expected in zip(receipts,verified):
        require(isinstance(actual,dict) and set(actual)==set(expected)|{"evidence_ref"}
                and all(actual[k]==v for k,v in expected.items())
                and isinstance(actual["evidence_ref"],str) and actual["evidence_ref"].strip(),
                "DISTILLATION_TOOL_RECEIPT_INVALID")
    require(row.get("prompt_digest")==digest({"messages":[v for i,v in enumerate(m) if i not in targets],
                                             "tools":tools,"tool_receipts":receipts})
            and row.get("output_digest")==digest([m[i] for i in targets])
            and row.get("example_digest")==digest({k:v for k,v in row.items() if k!="example_digest"}),
            "DISTILLATION_FORMAT_HASH_MISMATCH")
    return (row["case_id"],row["example_digest"],m,
            {"targets":targets,"base_revision":row["base_revision"],
             "tokenizer_sha256":row["tokenizer_sha256"],"template_sha256":row["template_sha256"],
             "tools":tools})


def validate_examples(rows,model_id=MODEL):
    require(model_id in (MODEL,CODER_MODEL),"DISTILLATION_MODEL_INVALID")
    require(isinstance(rows, list) and rows, "DISTILLATION_EMPTY_BATCH")
    seen, result = set(), []
    direct=[isinstance(row,dict) and row.get("schema") in DIRECT_SCHEMAS for row in rows]
    require(not any(direct) or all(direct),"DISTILLATION_DIRECT_NATIVE_MIXED_BATCH")
    for row in rows:
        if isinstance(row,dict) and row.get("schema") in DIRECT_SCHEMAS:
            normalized=validate_direct_native_pair(row,model_id)
            require(normalized[0] not in seen,"DISTILLATION_CASE_INVALID")
            seen.add(normalized[0])
            result.append(normalized)
            continue
        if isinstance(row,dict) and row.get("schema")==FORMAT_SCHEMA:
            normalized=validate_text_format(row,model_id)
            require(normalized[0] not in seen,"DISTILLATION_CASE_INVALID")
            seen.add(normalized[0])
            result.append(normalized)
            continue
        require(model_id==MODEL and isinstance(row, dict) and row.get("schema") == SCHEMA
                and row.get("teacher_model") == TEACHER
                and row.get("student_model") == MODEL
                and row.get("dataset_split") in ("sft", "recovery")
                and isinstance(row.get("case_id"), str) and row["case_id"].strip()
                and row.get("scenario_group") == row["case_id"]
                and row["case_id"] not in seen, "DISTILLATION_CASE_INVALID")
        m = row.get("messages")
        require(isinstance(m, list) and len(m) == 3 and all(
            isinstance(v, dict) and set(v) == {"role", "content"} and v["role"] == role
            and isinstance(v["content"], str) and v["content"].strip()
            for v, role in zip(m, ("system", "user", "assistant"))), "DISTILLATION_MESSAGES_INVALID")
        require(not any(s in v["content"] for v in m for s in
                        ("<|im_start|>", END, "<|vision_start|>", "<|vision_end|>",
                         "<think>", "</think>")), "DISTILLATION_TEMPLATE_CONTROL_INVALID")
        require(row.get("example_digest") == digest(m)
                and row.get("prompt_digest") == digest({"system": m[0]["content"], "user": m[1]["content"]}),
                "DISTILLATION_PROMPT_HASH_MISMATCH")
        try:
            task, answer = json.loads(m[1]["content"]), json.loads(m[2]["content"])
        except (TypeError, ValueError) as exc:
            raise DistillationError("DISTILLATION_JSON_INVALID") from exc
        require(isinstance(task, dict) and set(task) == {"task"} and isinstance(task["task"], dict)
                and task["task"].get("case_id") == row["case_id"]
                and task["task"].get("data_class") == "SYNTHETIC_QUALIFICATION"
                and row.get("input_digest") == digest(task["task"]) and isinstance(answer, dict)
                and row.get("output_digest") == digest(answer), "DISTILLATION_INPUT_OUTPUT_HASH_MISMATCH")
        seen.add(row["case_id"])
        result.append((row["case_id"], row["example_digest"], m))
    return result


def read_verified_batch(reader, version,model_id=MODEL):
    require(callable(reader), "DISTILLATION_TRUSTED_KB_READER_NOT_CONNECTED")
    require(isinstance(version, str) and version.strip(), "DISTILLATION_DATASET_VERSION_INVALID")
    # Owner-composed reader must check actual rights, independent acceptance,
    # split isolation and source/teacher artifact binding. Exceptions propagate.
    rows=reader(version)
    require(isinstance(rows,list),"DISTILLATION_EMPTY_BATCH")
    require(all(not isinstance(row,dict) or row.get("schema") not in (FORMAT_SCHEMA,*DIRECT_SCHEMAS) or
                row.get("dataset_version")==version for row in rows),
            "DISTILLATION_DATASET_VERSION_INVALID")
    return validate_examples(rows,model_id)


def native_trajectory_tokens(tokenizer,messages,completion_start,max_length):
    """Lossless JSON framing for original structured teacher trajectories.
    Each message retains every original field, including nulls, tool IDs,
    reasoning and arguments. Supervise the original assistant completion
    only. This is structured-text SFT, not native tool execution.
    """
    require(isinstance(messages,list) and 1<=completion_start==len(messages)-1
            and messages[-1]["role"]=="assistant","DISTILLATION_DIRECT_TRAJECTORY_INVALID")
    start,eos=tokenizer.convert_tokens_to_ids("<|im_start|>"),tokenizer.convert_tokens_to_ids(END)
    require(type(start) is int and type(eos) is int and start!=eos and
            tokenizer.convert_ids_to_tokens(start)=="<|im_start|>" and tokenizer.convert_ids_to_tokens(eos)==END,
            "DISTILLATION_CHAT_TEMPLATE_MISMATCH")
    segment = _native_exact_segments(tokenizer, start, eos)
    ids=[];labels=[]
    for i,message in enumerate(messages):
        # Escape role delimiters reversibly in JSON; no content is removed.
        value=json.dumps(message,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)
        value=value.replace("<",r"\u003c").replace(">",r"\u003e")
        require(json.loads(value)==message,"DISTILLATION_DIRECT_TRAJECTORY_INVALID")
        header=[start]+segment(message["role"]+"\n")
        body=segment(value)+[eos];tail=segment("\n")
        ids.extend(header+body+tail)
        labels.extend([-100]*len(header)+(body if i==completion_start else [-100]*len(body))+[-100]*len(tail))
    require(1<len(ids)<=max_length,"DISTILLATION_SEQUENCE_BUDGET_EXCEEDED")
    require(sum(x!=-100 for x in labels)>1 and labels.count(eos)==1,"DISTILLATION_ASSISTANT_MASK_INVALID")
    return ids,labels


def _native_exact_segments(tokenizer, start, eos):
    """Keep standard token IDs except for genuinely lossy original segments.

    Clone the pinned fast tokenizer only on demand. Removing Unicode
    normalization preserves literal source codepoints; splitting a literal
    control marker uses ordinary vocabulary pieces, not a real role token.
    Every accepted segment must round-trip with the original decoder.
    Neither the original tokenizer nor the teacher text is changed.
    """
    raw = None
    literal = None
    controls = re.compile(r"<\|[^\n]*?\|>")
    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=False,
                                clean_up_tokenization_spaces=False)
    def clone(code, *, split=False):
        backend = getattr(tokenizer, "backend_tokenizer", None)
        require(backend is not None, code)
        from tokenizers import Tokenizer
        copy = Tokenizer.from_str(backend.to_str())
        copy.normalizer = None
        if split:
            copy.encode_special_tokens = True
        return copy
    def ordinary(text):
        nonlocal raw
        ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
        require(all(type(i) is int for i in ids), "DISTILLATION_NATIVE_TOKEN_INVALID")
        if decode(ids) != text:
            if raw is None:
                raw = clone("DISTILLATION_NATIVE_TOKEN_ROUNDTRIP")
            ids = list(raw.encode(text, add_special_tokens=False).ids)
        require(decode(ids) == text, "DISTILLATION_NATIVE_TOKEN_ROUNDTRIP")
        return ids
    def segment(text):
        nonlocal literal
        if controls.search(text):
            ids = []
            for index, part in enumerate(re.split(r"(<\|[^\n]*?\|>)", text)):
                if not part:
                    continue
                if index % 2:
                    if literal is None:
                        literal = clone("DISTILLATION_TEMPLATE_CONTROL_INVALID", split=True)
                    part_ids = list(literal.encode(part, add_special_tokens=False).ids)
                    require(decode(part_ids) == part and all(
                        not controls.fullmatch(tokenizer.convert_ids_to_tokens(i) or "")
                        for i in part_ids), "DISTILLATION_TEMPLATE_CONTROL_INVALID")
                    ids.extend(part_ids)
                else:
                    ids.extend(ordinary(part))
        else:
            ids = ordinary(text)
        require(all(type(i) is int for i in ids), "DISTILLATION_NATIVE_TOKEN_INVALID")
        require(decode(ids) == text, "DISTILLATION_NATIVE_TOKEN_ROUNDTRIP")
        require(start not in ids and eos not in ids, "DISTILLATION_TEMPLATE_CONTROL_INVALID")
        return ids
    return segment


def native_pair_tokens(tokenizer, messages, max_length):
    """Native ChatML pair encoding without stripping or inserting a system prompt.

    This is a format adapter, not a grant of learning rights. Keep the
    original reasoning text (including think markers) and all whitespace.
    The model's actual special-token IDs provide the role boundaries.
    """
    require(isinstance(messages, list) and len(messages) == 2 and all(
        isinstance(m, dict) and set(m) == {"role", "content"} and
        m["role"] == role and isinstance(m["content"], str) and
        bool(m["content"].strip())
        for m, role in zip(messages, ("user", "assistant"))),
        "DISTILLATION_NATIVE_PAIR_INVALID")
    start, eos = tokenizer.convert_tokens_to_ids("<|im_start|>"), tokenizer.convert_tokens_to_ids(END)
    require(type(start) is int and type(eos) is int and start != eos and
            tokenizer.convert_ids_to_tokens(start) == "<|im_start|>" and
            tokenizer.convert_ids_to_tokens(eos) == END,
            "DISTILLATION_CHAT_TEMPLATE_MISMATCH")
    # Encode the original contents and the framing as separate segments so
    # assistant supervision never crosses a BPE boundary into its role header.
    segment = _native_exact_segments(tokenizer, start, eos)
    prefix = [start] + segment("user\n") + segment(messages[0]["content"]) + [eos] + segment("\n") + [start] + segment("assistant\n")
    answer = segment(messages[1]["content"]) + [eos]
    tail = segment("\n")
    ids = prefix + answer + tail
    require(1 < len(ids) <= max_length, "DISTILLATION_SEQUENCE_BUDGET_EXCEEDED")
    require(start not in answer and answer.count(eos) == 1,
            "DISTILLATION_TEMPLATE_CONTROL_INVALID")
    return ids, [-100] * len(prefix) + answer + [-100] * len(tail)


def completion_tokens(tokenizer, messages, max_length):
    """Official non-thinking template, completion-only labels, no truncation."""
    prefix = tokenizer.apply_chat_template(messages[:2], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
    full = tokenizer.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=False, enable_thinking=False)
    require(isinstance(prefix, str) and isinstance(full, str)
            and full == prefix + messages[2]["content"].strip() + END + "\n",
            "DISTILLATION_CHAT_TEMPLATE_MISMATCH")
    data = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = list(data["input_ids"]), list(data["offset_mapping"])
    require(len(ids) == len(offsets) and 1 < len(ids) <= max_length,
            "DISTILLATION_SEQUENCE_BUDGET_EXCEEDED")
    labels = []
    boundary = len(prefix)
    for token, (start, end) in zip(ids, offsets):
        require(0 <= start <= end <= len(full) and not (start < boundary < end),
                "DISTILLATION_TOKEN_BOUNDARY_INVALID")
        labels.append(token if start >= boundary and end > start else -100)
    require(labels[0] == -100 and tokenizer.convert_tokens_to_ids(END) in labels
            and sum(v != -100 for v in labels) > 1, "DISTILLATION_ASSISTANT_MASK_INVALID")
    return ids, labels


def text_format_tokens(tokenizer, messages, targets, max_length,model_id=MODEL):
    """Use the real chat template, supervising only explicitly selected answers and EOS."""
    full=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=False,
                                       enable_thinking=False)
    require(isinstance(full,str),"DISTILLATION_CHAT_TEMPLATE_MISMATCH")
    if model_id==CODER_MODEL:
        require(tokenizer.eos_token==END,"DISTILLATION_CODER_EOS_INVALID")
    turns=list(re.finditer(r"<\|im_start\|>(system|user|assistant)\n(.*?)<\|im_end\|>",full,re.S))
    require(len(turns)==len(messages),"DISTILLATION_CHAT_TEMPLATE_MISMATCH")
    spans=[]
    pos=0
    for i,(turn,message) in enumerate(zip(turns,messages)):
        require(not full[pos:turn.start()].strip() and turn.group(1)==message["role"],
                "DISTILLATION_CHAT_TEMPLATE_MISMATCH")
        pos=turn.end()
        body=turn.group(2)
        answer=message["content"].strip()
        if message["role"]=="assistant":
            header=body[:-len(answer)] if body.endswith(answer) else None
            require(header in (("",) if model_id==CODER_MODEL else ("","<think>\n\n</think>\n\n")),
                    "DISTILLATION_CHAT_TEMPLATE_MISMATCH")
            if i in targets:
                spans.append((turn.start(2)+len(header),turn.end()))
        else:
            require(body.strip()==answer,"DISTILLATION_CHAT_TEMPLATE_MISMATCH")
    require(not full[pos:].strip() and len(spans)==len(targets),
            "DISTILLATION_CHAT_TEMPLATE_MISMATCH")
    data=tokenizer(full,add_special_tokens=False,return_offsets_mapping=True)
    ids,offsets=list(data["input_ids"]),list(data["offset_mapping"])
    require(len(ids)==len(offsets) and 1<len(ids)<=max_length,
            "DISTILLATION_SEQUENCE_BUDGET_EXCEEDED")
    labels=[]
    eos=tokenizer.convert_tokens_to_ids(END)
    counts=[0]*len(spans); ends=[0]*len(spans)
    for token,(start,end) in zip(ids,offsets):
        require(0<=start<=end<=len(full) and not any(start<b<end for span in spans for b in span),
                "DISTILLATION_TOKEN_BOUNDARY_INVALID")
        active=next((i for i,(lo,hi) in enumerate(spans) if lo<=start<end<=hi),None)
        labels.append(token if active is not None else -100)
        if active is not None:
            counts[active]+=1
            if token==eos: ends[active]+=1
    require(labels[0]==-100 and all(c>1 and e==1 for c,e in zip(counts,ends)),
            "DISTILLATION_ASSISTANT_MASK_INVALID")
    return ids,labels


def tool_trajectory_tokens(tokenizer, messages, targets, tools, max_length,model_id=MODEL):
    full=tokenizer.apply_chat_template(messages,tools=tools,tokenize=False,
                                        add_generation_prompt=False,enable_thinking=False)
    require(isinstance(full,str),"DISTILLATION_CHAT_TEMPLATE_MISMATCH")
    turns=list(re.finditer(r"<\|im_start\|>(system|user|assistant)\n(.*?)<\|im_end\|>",full,re.S))
    groups=[]
    for i,m in enumerate(messages):
        if m["role"]=="tool" and groups and messages[groups[-1][0]]["role"]=="tool":
            groups[-1].append(i)
        else: groups.append([i])
    require(len(turns)==len(groups),"DISTILLATION_CHAT_TEMPLATE_MISMATCH")
    spans=[]; pos=0
    for turn, indices in zip(turns,groups):
        i=indices[0]; m=messages[i]; role=m["role"]; body=turn.group(2)
        require(not full[pos:turn.start()].strip() and turn.group(1)==("user" if role=="tool" else role),
                "DISTILLATION_CHAT_TEMPLATE_MISMATCH")
        pos=turn.end()
        if role=="system":
            require((body.startswith(m["content"].strip()+"\n\n") if model_id==CODER_MODEL else body.endswith("\n\n"+m["content"].strip())) and "<tools>" in body,
                    "DISTILLATION_CHAT_TEMPLATE_MISMATCH")
        elif role=="tool":
            expected="\n".join("<tool_response>\n"+messages[j]["content"]+"\n</tool_response>" for j in indices)
            require(body.strip()==expected,"DISTILLATION_TOOL_RENDER_MISMATCH")
        elif role=="user":
            require(body.strip()==m["content"].strip(),"DISTILLATION_CHAT_TEMPLATE_MISMATCH")
        else:
            header="<think>\n\n</think>\n\n"
            prefix=header if model_id==MODEL and body.startswith(header) else ""
            answer=body[len(prefix):]
            if "tool_calls" not in m:
                require(answer==m["content"].strip(),"DISTILLATION_CHAT_TEMPLATE_MISMATCH")
            elif model_id==CODER_MODEL:
                rendered=list(re.finditer(r"<tool_call>\n(.*?)\n</tool_call>",answer,re.S))
                require(len(rendered)==len(m["tool_calls"]),"DISTILLATION_TOOL_RENDER_MISMATCH")
                offset=0
                for call,match in zip(m["tool_calls"],rendered):
                    require(not answer[offset:match.start()].strip(),"DISTILLATION_TOOL_RENDER_MISMATCH")
                    try: value=json.loads(match.group(1))
                    except ValueError as exc:
                        raise DistillationError("DISTILLATION_TOOL_RENDER_MISMATCH") from exc
                    require(digest(value)==digest(call["function"]),"DISTILLATION_TOOL_RENDER_MISMATCH")
                    offset=match.end()
                require(not answer[offset:].strip(),"DISTILLATION_TOOL_RENDER_MISMATCH")
            else:
                rendered=list(re.finditer(r"<tool_call>\n<function=([^>]+)>\n(.*?)</function>\n</tool_call>",answer,re.S))
                require(len(rendered)==len(m["tool_calls"]),"DISTILLATION_TOOL_RENDER_MISMATCH")
                offset=0
                for call, match in zip(m["tool_calls"],rendered):
                    f=call["function"]
                    require(not answer[offset:match.start()].strip() and match.group(1)==f["name"],
                            "DISTILLATION_TOOL_RENDER_MISMATCH")
                    offset=match.end(); args=match.group(2)
                    params=list(re.finditer(r"<parameter=([^>]+)>\n(.*?)\n</parameter>\n",args,re.S))
                    require("".join(p.group(0) for p in params)==args
                            and len(params)==len(f["arguments"]),"DISTILLATION_TOOL_RENDER_MISMATCH")
                    received={}
                    for param in params:
                        name,value=param.groups()
                        require(name in f["arguments"] and name not in received,
                                "DISTILLATION_TOOL_RENDER_MISMATCH")
                        expected=f["arguments"][name]
                        if isinstance(expected,str):
                            require(value==expected,"DISTILLATION_TOOL_RENDER_MISMATCH")
                        else:
                            try: observed=json.loads(value)
                            except ValueError as exc:
                                raise DistillationError("DISTILLATION_TOOL_RENDER_MISMATCH") from exc
                            require(digest(observed)==digest(expected),"DISTILLATION_TOOL_RENDER_MISMATCH")
                        received[name]=True
                require(not answer[offset:].strip(),"DISTILLATION_TOOL_RENDER_MISMATCH")
            if i in targets:
                spans.append((turn.start(2)+len(prefix),turn.end()))
    require(not full[pos:].strip() and len(spans)==len(targets),"DISTILLATION_CHAT_TEMPLATE_MISMATCH")
    data=tokenizer(full,add_special_tokens=False,return_offsets_mapping=True)
    ids,offsets=list(data["input_ids"]),list(data["offset_mapping"])
    require(len(ids)==len(offsets) and 1<len(ids)<=max_length,"DISTILLATION_SEQUENCE_BUDGET_EXCEEDED")
    labels=[]; eos=tokenizer.convert_tokens_to_ids(END)
    counts=[0]*len(spans); ends=[0]*len(spans)
    for token,(start,end) in zip(ids,offsets):
        require(0<=start<=end<=len(full) and not any(start<b<end for span in spans for b in span),
                "DISTILLATION_TOKEN_BOUNDARY_INVALID")
        active=next((i for i,(lo,hi) in enumerate(spans) if lo<=start<end<=hi),None)
        labels.append(token if active is not None else -100)
        if active is not None:
            counts[active]+=1
            if token==eos: ends[active]+=1
    require(labels[0]==-100 and all(c>1 and e==1 for c,e in zip(counts,ends)),
            "DISTILLATION_ASSISTANT_MASK_INVALID")
    return ids,labels


def encode_example(tokenizer,row,max_length,revision,hashes,model_id=MODEL):
    if len(row)==3:
        require(model_id==MODEL,"DISTILLATION_LEGACY_MODEL_INVALID")
        case,sha,m=row
        return case,sha,*completion_tokens(tokenizer,m,max_length)
    case,sha,m,metadata=row
    require(metadata.get("model_id",MODEL)==model_id,"DISTILLATION_FORMAT_MODEL_SPLIT_INVALID")
    require(metadata.get("decision_only") is not True,"DISTILLATION_DECISION_ONLY_SOURCE")
    if metadata.get("direct_original") is True:
        # The actual checkpoint/tokenizer hashes are validated by _run_sft_rows.
        if "trajectory_completion_start" in metadata:
            return case,sha,*native_trajectory_tokens(tokenizer,m,metadata["trajectory_completion_start"],max_length)
        return case,sha,*native_pair_tokens(tokenizer,m,max_length)
    template=tokenizer.chat_template
    require(isinstance(template,str) and metadata["base_revision"]==revision and
            metadata["tokenizer_sha256"]==hashes.get("tokenizer.json") and
            metadata["template_sha256"]==hashlib.sha256(template.encode("utf-8")).hexdigest(),
            "DISTILLATION_FORMAT_TOKENIZER_BINDING_MISMATCH")
    if metadata.get("native_pair") is True:
        return case,sha,*native_pair_tokens(tokenizer,m,max_length)
    if "tools" in metadata:
        return case,sha,*tool_trajectory_tokens(tokenizer,m,metadata["targets"],metadata["tools"],max_length,model_id)
    return case,sha,*text_format_tokens(tokenizer,m,metadata["targets"],max_length,model_id)


def encode_training_and_holdout(tokenizer,rows,holdout_rows,max_length,revision,hashes,model_id=MODEL):
    # V1 rows have three fields; V2 rows also carry verified format metadata.
    # The encoded contract is uniformly four fields for both versions.
    encoded=[encode_example(tokenizer,row,max_length,revision,hashes,model_id) for row in rows]
    train_ids={row[0] for row in encoded}
    require(len(train_ids)==len(encoded),"DISTILLATION_CASE_INVALID")
    holdout=[]
    if holdout_rows is not None:
        require(isinstance(holdout_rows,list) and holdout_rows,"DISTILLATION_HOLDOUT_INVALID")
        for row in holdout_rows:
            require(isinstance(row,(tuple,list)) and len(row)==3,"DISTILLATION_HOLDOUT_INVALID")
            case,sha,messages=row
            require(case not in train_ids,"DISTILLATION_HOLDOUT_LEAKED")
            require(isinstance(case,str) and bool(case) and sha==digest(messages),
                    "DISTILLATION_HOLDOUT_INVALID")
            train_ids.add(case)
            holdout.append((case,sha,*(completion_tokens(tokenizer,messages,max_length) if model_id==MODEL else text_format_tokens(tokenizer,messages,[len(messages)-1],max_length,model_id))))
    return encoded,holdout


def publish_training_receipt(stage,report,receipt_context,checkpoint_state):
    # Direct-script and package workers must use the same installed source.
    if __package__:
        from .adapter_receipts import publish_trained_receipt
    else:
        from adapter_receipts import publish_trained_receipt
    return publish_trained_receipt(stage,report,receipt_context,checkpoint_state)


def adapter_digest(params):
    import torch
    sha = hashlib.sha256()
    for name, parameter in params:
        sha.update(name.encode("utf-8") + b"\0")
        sha.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return sha.hexdigest()


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class OptimizerCheckpoint:
    """Durable step-boundary state in the existing trainer's private job directory.

    The caller MUST bind assert_current to the existing AI Core writer lease.
    This is a persistence mechanism, not a lease issuer or dataset authorization.
    """
    SCHEMA = "gace.qwen-optimizer-checkpoint/v1"

    def __init__(self, root, *, binding, writer_id, epoch, assert_current, allow_step_gaps=False):
        require(isinstance(binding, dict) and binding and isinstance(writer_id, str)
                and writer_id.strip() and type(epoch) is int and epoch >= 0
                and callable(assert_current), "DISTILLATION_CHECKPOINT_OWNER_REQUIRED")
        require(type(allow_step_gaps) is bool, "DISTILLATION_RESUME_POLICY_INVALID")
        self.allow_step_gaps = allow_step_gaps
        self.root, self.binding = Path(root), digest(binding)
        self.writer_id, self.epoch, self.assert_current = writer_id, epoch, assert_current
        self._fence()
        require(self.root.parent.is_dir() and not self.root.is_symlink(),
                "DISTILLATION_RESUME_PATH_INVALID")
        self.root.mkdir(mode=0o700, exist_ok=True)
        self._private(self.root, directory=True)
        _fsync_dir(self.root.parent)

    def _fence(self):
        require(self.assert_current(self.writer_id, self.epoch) is True,
                "DISTILLATION_STALE_WRITER")

    @staticmethod
    def _private(path, *, directory=False):
        st = path.lstat()
        require((stat.S_ISDIR(st.st_mode) if directory else stat.S_ISREG(st.st_mode))
                and st.st_uid == os.geteuid() and st.st_mode & 0o077 == 0,
                "DISTILLATION_RESUME_PATH_INVALID")

    def _latest(self):
        pointer = self.root / "latest.json"
        if not pointer.exists() and not pointer.is_symlink():
            return None
        self._private(pointer)
        row = json.loads(pointer.read_text(encoding="utf-8"))
        required = {"schema", "binding", "writer_id", "epoch", "step", "directory", "state_sha256"}
        require(isinstance(row, dict) and required <= set(row) <= required | {"previous"}
                and row["schema"] == self.SCHEMA and row["binding"] == self.binding
                and type(row["step"]) is int and row["step"] > 0
                and type(row["epoch"]) is int and 0 <= row["epoch"] <= self.epoch
                and isinstance(row["writer_id"], str) and row["writer_id"]
                and (row["epoch"] < self.epoch or row["writer_id"] == self.writer_id)
                and isinstance(row["state_sha256"], str) and HASH.fullmatch(row["state_sha256"])
                and row["directory"] == f"step-{row['step']:08d}-{row['state_sha256']}",
                "DISTILLATION_RESUME_BINDING_MISMATCH")
        prior = row.get("previous")
        if prior is not None:
            require(isinstance(prior, dict) and set(prior) == {"step", "directory", "state_sha256"}
                    and type(prior["step"]) is int and 0 < prior["step"] < row["step"]
                    and (self.allow_step_gaps or prior["step"] == row["step"] - 1)
                    and isinstance(prior["state_sha256"], str) and HASH.fullmatch(prior["state_sha256"])
                    and prior["directory"] == f"step-{prior['step']:08d}-{prior['state_sha256']}",
                    "DISTILLATION_RESUME_PREVIOUS_INVALID")
        return row

    def _prune_committed_previous(self, prior):
        if prior is None:
            return
        self._fence()
        folder = self.root / prior["directory"]
        if not folder.exists() and not folder.is_symlink():
            return
        self._private(folder, directory=True)
        state_file = folder / "state.pt"
        self._private(state_file)
        require(set(p.name for p in folder.iterdir()) == {"state.pt"}
                and file_digest(state_file) == prior["state_sha256"],
                "DISTILLATION_RESUME_RETENTION_INTEGRITY")
        self._fence()
        state_file.unlink()
        folder.rmdir()
        _fsync_dir(self.root)

    def completed_reference(self):
        """Exact committed pointer, bound into the existing candidate manifest."""
        self._fence()
        row = self._latest()
        require(row is not None, "DISTILLATION_RESUME_STATE_REQUIRED")
        return row

    @classmethod
    def read_completed(cls, root, expected, *, fence):
        """Read an immutable predecessor selected by the existing owner.
        The caller verifies its published manifest and completed writer generation.
        No directory is created and no predecessor bytes are changed.
        """
        require(isinstance(expected, dict) and expected.get("schema") == cls.SCHEMA
                and type(expected.get("step")) is int and expected["step"] > 0
                and type(expected.get("epoch")) is int and expected["epoch"] > 0
                and isinstance(expected.get("writer_id"), str) and expected["writer_id"]
                and isinstance(expected.get("binding"), str) and HASH.fullmatch(expected["binding"])
                and isinstance(expected.get("state_sha256"), str) and HASH.fullmatch(expected["state_sha256"])
                and expected.get("directory") == f"step-{expected['step']:08d}-{expected['state_sha256']}",
                "DISTILLATION_RESUME_BINDING_MISMATCH")
        fence()
        root = Path(root)
        cls._private(root, directory=True)
        pointer = root / "latest.json"
        cls._private(pointer)
        require(json.loads(pointer.read_text(encoding="utf-8")) == expected,
                "DISTILLATION_RESUME_BINDING_MISMATCH")
        return cls._read_bound_state(root, expected, fence)

    @classmethod
    def _read_bound_state(cls, root, row, fence):
        import torch
        folder = root / row["directory"]
        cls._private(folder, directory=True)
        state_file = folder / "state.pt"
        cls._private(state_file)
        require(file_digest(state_file) == row["state_sha256"], "DISTILLATION_RESUME_HASH_MISMATCH")
        state = torch.load(state_file, map_location="cpu", weights_only=True)
        require(isinstance(state, dict) and state.get("binding") == row["binding"]
                and state.get("step") == row["step"] and state.get("epoch") == row["epoch"]
                and state.get("writer_id") == row["writer_id"], "DISTILLATION_RESUME_STATE_MISMATCH")
        fence()
        return state

    def load(self, *, resume):
        self._fence()
        row = self._latest()
        require(bool(row) == bool(resume), "DISTILLATION_RESUME_STATE_REQUIRED" if resume else "DISTILLATION_RESUME_ALREADY_EXISTS")
        if row is None:
            return None
        return self._read_bound_state(self.root, row, self._fence)

    def save(self, state):
        import torch
        self._fence()
        previous = self._latest()
        last_step = previous["step"] if previous else 0
        require(type(state["step"]) is int and state["step"] > last_step
                and (self.allow_step_gaps or state["step"] == last_step + 1),
                "DISTILLATION_RESUME_STEP_CONFLICT")
        state = {**state, "binding": self.binding, "epoch": self.epoch, "writer_id": self.writer_id}
        staging = Path(tempfile.mkdtemp(prefix=".step-", dir=self.root))
        temporary = None
        try:
            state_file = staging / "state.pt"
            with state_file.open("xb") as stream:
                os.fchmod(stream.fileno(), 0o600)
                torch.save(state, stream)
                stream.flush()
                os.fsync(stream.fileno())
            sha = file_digest(state_file)
            row = {"schema": self.SCHEMA, "binding": self.binding, "writer_id": self.writer_id,
                   "epoch": self.epoch, "step": state["step"],
                   "directory": f"step-{state['step']:08d}-{sha}", "state_sha256": sha}
            if previous is not None:
                row["previous"] = {k: previous[k] for k in ("step", "directory", "state_sha256")}
            _fsync_dir(staging)
            self._fence()
            target = self.root / row["directory"]
            if target.exists():
                self._private(target, directory=True)
                self._private(target / "state.pt")
                require(file_digest(target / "state.pt") == sha, "DISTILLATION_RESUME_HASH_MISMATCH")
            else:
                os.rename(staging, target)
            _fsync_dir(self.root)
            fd, name = tempfile.mkstemp(prefix=".latest-", dir=self.root)
            temporary = Path(name)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(row, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            self._fence()
            os.replace(temporary, self.root / "latest.json")
            temporary = None
            _fsync_dir(self.root)
            self._fence()
            # The latest and immediately preceding committed states stay intact.
            # Unreferenced crash remnants and foreign files are not removed.
            if previous is not None:
                self._prune_committed_previous(previous.get("previous"))
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
            if staging.exists():
                shutil.rmtree(staging)


def supervised_causal_loss(model, inputs, targets):
    """Evaluate the causal vocabulary head only at supervised positions.

    Batch-size-one contract matches the existing optimizer. The transformer
    still processes the entire original input; only ignored label logits are
    skipped. No truncation, token masking change, or fallback on API mismatch.
    """
    import torch
    require(inputs.ndim == 2 and inputs.shape == targets.shape and inputs.shape[0] == 1,
            "DISTILLATION_SELECTIVE_LOGITS_SHAPE_INVALID")
    shifted = targets[0, 1:]
    positions = torch.nonzero(shifted != -100, as_tuple=False).flatten()
    require(positions.numel() > 0, "DISTILLATION_NO_SUPERVISION")
    output = model(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                   use_cache=False, logits_to_keep=positions)
    logits = output.logits
    require(logits.ndim == 3 and logits.shape[:2] == (1, positions.numel()),
            "DISTILLATION_SELECTIVE_LOGITS_UNSUPPORTED")
    return torch.nn.functional.cross_entropy(logits[0].float(), shifted.index_select(0, positions))


def chunked_supervised_causal_loss(model, inputs, targets, *, positions_per_block=128):
    """Qualification path for full original long sequences on CPU.

    The decoder sees the complete causal sequence exactly once. Only the
    vocabulary projection/loss is divided into computational blocks. Each
    supervised label contributes once with the same global token denominator.
    Checkpoint each block so backward does not retain all vocabulary logits.
    No original text, input token, target token or attention context is cut.
    """
    import torch
    from torch.utils.checkpoint import checkpoint as checkpoint_block
    from transformers import Qwen3_5ForCausalLM
    require(inputs.ndim==2 and inputs.shape==targets.shape and inputs.shape[0]==1
            and inputs.device.type=="cpu" and type(positions_per_block) is int
            and positions_per_block>0,"DISTILLATION_SELECTIVE_LOGITS_SHAPE_INVALID")
    base=model.get_base_model() if callable(getattr(model,"get_base_model",None)) else model
    require(isinstance(base,Qwen3_5ForCausalLM),"DISTILLATION_SELECTIVE_LOGITS_UNSUPPORTED")
    head=base.get_output_embeddings()
    require(type(head) is torch.nn.Linear and not any(p.requires_grad for p in head.parameters()),
            "DISTILLATION_SELECTIVE_LOGITS_UNSUPPORTED")
    shifted=targets[0,1:]
    positions=torch.nonzero(shifted!=-100,as_tuple=False).flatten()
    require(positions.numel()>0,"DISTILLATION_NO_SUPERVISION")
    hidden=base.model(input_ids=inputs,attention_mask=torch.ones_like(inputs),
                      use_cache=False,return_dict=True).last_hidden_state
    require(hidden.ndim==3 and hidden.shape[:2]==inputs.shape,
            "DISTILLATION_SELECTIVE_LOGITS_UNSUPPORTED")
    def block_loss(features,labels):
        return torch.nn.functional.cross_entropy(head(features).float(),labels,reduction="sum")
    losses=[]
    for block in positions.split(positions_per_block):
        features=hidden[0].index_select(0,block)
        labels=shifted.index_select(0,block)
        loss=(checkpoint_block(block_loss,features,labels,use_reentrant=False)
              if torch.is_grad_enabled() and features.requires_grad else block_loss(features,labels))
        losses.append(loss)
    return torch.stack(losses).sum()/positions.numel()


def optimize(model, encoded, *, device, epochs, accumulation, seed, learning_rate, on_step=None,
             checkpoint=None, resume_checkpoint=False, step_observer=None, selective_logits=False, chunked_positions=None,
             retain_step_gradients=True):
    """Actual optimizer steps; durable resume only at committed accumulation boundaries."""
    import torch
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    require(params and all("lora_" in n for n, _ in params), "DISTILLATION_LORA_TARGET_INVALID")
    require(encoded and type(epochs) is int and epochs > 0 and type(accumulation) is int and accumulation > 0,
            "DISTILLATION_OPTIMIZER_CONFIG_INVALID")
    require(not resume_checkpoint or isinstance(checkpoint, OptimizerCheckpoint), "DISTILLATION_RESUME_STATE_REQUIRED")
    require(type(retain_step_gradients) is bool,"DISTILLATION_STEP_CALLBACK_CONFIG_INVALID")
    require(type(selective_logits) is bool and (not selective_logits or device == "cpu"),
            "DISTILLATION_SELECTIVE_LOGITS_CONFIG_INVALID")
    require(chunked_positions is None or (selective_logits and type(chunked_positions) is int and chunked_positions>0),
            "DISTILLATION_CHUNKED_LOGITS_CONFIG_INVALID")
    before = adapter_digest(params)
    optimizer = torch.optim.AdamW([p for _, p in params], lr=learning_rate)
    order, rng = list(range(len(encoded))), random.Random(seed)
    loss_sum, updates, supervised, epoch, next_start = 0.0, 0, 0, 0, 0
    optimizer_binding = digest({"encoded": encoded, "device": device, "epochs": epochs,
                                "accumulation": accumulation, "seed": seed, "learning_rate": learning_rate,
                                "parameters": [(name, list(p.shape), str(p.dtype)) for name, p in params],
                                "initial_adapter": before,
                                **({"loss_mode": "chunked_supervised_logits_v1", "positions_per_block": chunked_positions}
                                   if chunked_positions is not None else
                                   {"loss_mode": "supervised_logits_v1"} if selective_logits else {})})
    if checkpoint is not None:
        require(isinstance(checkpoint, OptimizerCheckpoint), "DISTILLATION_CHECKPOINT_OWNER_REQUIRED")
        saved = checkpoint.load(resume=resume_checkpoint)
        if saved is not None:
            require(saved.get("optimizer_binding") == optimizer_binding and saved.get("initial_adapter") == before,
                    "DISTILLATION_RESUME_OPTIMIZER_MISMATCH")
            epoch, next_start, updates = saved["epoch_index"], saved["next_start"], saved["step"]
            order, loss_sum, supervised = saved["order"], saved["loss_sum"], saved["supervised_tokens"]
            groups = (len(encoded) + accumulation - 1) // accumulation
            require(type(epoch) is int and 0 <= epoch <= epochs and type(next_start) is int
                    and 0 <= next_start < len(encoded) and next_start % accumulation == 0
                    and (epoch < epochs or next_start == 0)
                    and sorted(order) == list(range(len(encoded)))
                    and updates == epoch * groups + next_start // accumulation
                    and type(loss_sum) in (int, float) and math.isfinite(loss_sum)
                    and type(supervised) is int and supervised > 0, "DISTILLATION_RESUME_CURSOR_INVALID")
            expected_tokens = epoch * sum(sum(v != -100 for v in row[3][1:]) for row in encoded)
            expected_tokens += sum(sum(v != -100 for v in encoded[i][3][1:]) for i in order[:next_start])
            require(supervised == expected_tokens and set(saved["adapter"]) == {n for n, _ in params},
                    "DISTILLATION_RESUME_STATE_MISMATCH")
            with torch.no_grad():
                for name, param in params:
                    value = saved["adapter"][name]
                    require(isinstance(value, torch.Tensor) and value.shape == param.shape and value.dtype == param.dtype,
                            "DISTILLATION_RESUME_ADAPTER_INVALID")
                    param.copy_(value.to(param.device))
            require(adapter_digest(params) == saved["adapter_sha256"], "DISTILLATION_RESUME_ADAPTER_INVALID")
            optimizer.load_state_dict(saved["optimizer"])
            rng.setstate(saved["order_rng"])
            random.setstate(saved["python_rng"])
            torch.set_rng_state(saved["torch_rng"])
            if device == "cuda":
                require(isinstance(saved["cuda_rng"], list) and len(saved["cuda_rng"]) == torch.cuda.device_count(),
                        "DISTILLATION_RESUME_CUDA_RNG_INVALID")
                torch.cuda.set_rng_state_all(saved["cuda_rng"])
    while epoch < epochs:
        if next_start == 0:
            rng.shuffle(order)
        for start in range(next_start, len(order), accumulation):
            step_started = time.perf_counter()
            if checkpoint is not None:
                checkpoint._fence()
            group = order[start:start + accumulation]
            optimizer.zero_grad(set_to_none=True)
            count = sum(sum(v != -100 for v in encoded[i][3][1:]) for i in group)
            require(count > 0, "DISTILLATION_NO_SUPERVISION")
            for i in group:
                _, _, ids, labels = encoded[i]
                n = sum(v != -100 for v in labels[1:])
                require(n > 0, "DISTILLATION_NO_SUPERVISION")
                inputs = torch.tensor([ids], dtype=torch.long, device=device)
                targets = torch.tensor([labels], dtype=torch.long, device=device)
                loss = (chunked_supervised_causal_loss(model, inputs, targets, positions_per_block=chunked_positions)
                        if chunked_positions is not None else supervised_causal_loss(model, inputs, targets) if selective_logits else
                        model(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                              labels=targets, use_cache=False).loss)
                value = float(loss.detach().cpu())
                require(math.isfinite(value), "DISTILLATION_NONFINITE_LOSS")
                (loss * (n / count)).backward()
                loss_sum += value * n
                supervised += n
                del loss, inputs, targets
            norm = torch.nn.utils.clip_grad_norm_([p for _, p in params], 1.0, error_if_nonfinite=True)
            require(torch.isfinite(norm).item(), "DISTILLATION_NONFINITE_GRADIENT")
            if checkpoint is not None:
                checkpoint._fence()
            optimizer.step()
            # Match the decision trainer's committed-step resource release.
            # A legacy explicit step callback may inspect the just-used gradients;
            # preserve that contract, but do not retain them in the normal owner path.
            if on_step is None or not retain_step_gradients:
                optimizer.zero_grad(set_to_none=True)
            updates += 1
            next_start = start + accumulation
            next_epoch = epoch
            if next_start >= len(order):
                next_epoch, next_start = epoch + 1, 0
            compute_finished = time.perf_counter()
            if checkpoint is not None:
                checkpoint.save({"step": updates, "epoch_index": next_epoch, "next_start": next_start,
                    "order": list(order), "loss_sum": loss_sum, "supervised_tokens": supervised,
                    "optimizer_binding": optimizer_binding, "initial_adapter": before,
                    "adapter": {n: p.detach().cpu().clone() for n, p in params},
                    "adapter_sha256": adapter_digest(params), "optimizer": optimizer.state_dict(),
                    "order_rng": rng.getstate(), "python_rng": random.getstate(),
                    "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else None})
            checkpoint_finished = time.perf_counter()
            if on_step is not None:
                on_step(model, updates)
                if retain_step_gradients:
                    optimizer.zero_grad(set_to_none=True)
            if step_observer is not None:
                finished = time.perf_counter()
                step_observer({"step": updates, "supervised_tokens": count,
                    "input_tokens": sum(len(encoded[i][2]) for i in group),
                    "compute_s": compute_finished-step_started,
                    "checkpoint_s": checkpoint_finished-compute_finished,
                    "step_artifact_s": finished-checkpoint_finished,
                    "wall_s": finished-step_started})
        epoch, next_start = epoch + 1, 0
    after = adapter_digest(params)
    require(updates > 0 and before != after and supervised > 0, "DISTILLATION_WEIGHTS_NOT_UPDATED")
    return {"optimizer_steps": updates, "supervised_tokens": supervised,
            "mean_training_loss": loss_sum / supervised, "adapter_before_sha256": before,
            "adapter_after_sha256": after}


def verify_checkpoint(root, revision, hashes,model_id=MODEL):
    require(model_id in (MODEL,CODER_MODEL),"DISTILLATION_MODEL_INVALID")
    require(isinstance(revision, str) and REV.fullmatch(revision)
            and isinstance(hashes, dict) and hashes and root.is_dir() and not root.is_symlink(),
            "DISTILLATION_CHECKPOINT_IDENTITY_REQUIRED")
    files = {p.name for p in root.iterdir() if p.is_file()}
    require({"config.json", "tokenizer.json", "tokenizer_config.json"} <= files
            and any(n.endswith(".safetensors") for n in files)
            and files == set(hashes) and not any(p.is_symlink() or not p.is_file() for p in root.iterdir()),
            "DISTILLATION_CHECKPOINT_FILES_INVALID")
    for name, expected in hashes.items():
        require(isinstance(expected, str) and HASH.fullmatch(expected)
                and file_digest(root / name) == expected, "DISTILLATION_CHECKPOINT_HASH_MISMATCH")
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if model_id==CODER_MODEL:
        require(revision==CODER_REVISION and cfg.get("model_type")=="qwen2" and
                cfg.get("architectures")==["Qwen2ForCausalLM"] and cfg.get("hidden_size")==3584 and
                cfg.get("num_hidden_layers")==28 and cfg.get("vocab_size")==152064,
                "DISTILLATION_NOT_CODER_7B")
        return
    tc = cfg.get("text_config", {})
    require(cfg.get("model_type") == "qwen3_5" and tc.get("hidden_size") == 2560
            and tc.get("num_hidden_layers") == 32 and tc.get("vocab_size") == 248320,
            "DISTILLATION_NOT_QWEN35_4B")


def run_sft(*, read_authorized_verified_batch, dataset_version, checkpoint_dir,
            checkpoint_revision, checkpoint_sha256, output_dir, device, dtype,
            epochs=1, max_length=2048, accumulation=4, cpu_threads=6,
            seed=42, learning_rate=1e-4, previous_adapter=None, previous_adapter_sha256=None,
            holdout_rows=None, on_step=None, checkpoint_state=None, resume_checkpoint=False, receipt_context=None, model_id=MODEL, chunked_positions=None,
            retain_step_gradients=True,native_education_selective_logits=False):
    """Offline training only; neither production adoption nor quality approval."""
    require(callable(read_authorized_verified_batch),"DISTILLATION_TRUSTED_KB_READER_NOT_CONNECTED")
    origins=[]
    direct=[]
    teacher_models=set()
    def reader(version):
        raw=read_authorized_verified_batch(version)
        if isinstance(raw,list):
            origins.extend(is_teacher_derived(r) for r in raw if isinstance(r,dict))
            direct.extend(r.get("schema") in DIRECT_SCHEMAS for r in raw if isinstance(r,dict))
            teacher_models.update(r["teacher_model"] for r in raw if isinstance(r,dict) and is_teacher_derived(r))
        return raw
    rows = read_verified_batch(reader, dataset_version,model_id)
    require(not any(len(row)==4 and row[3].get("decision_only") for row in rows),"DISTILLATION_DECISION_ONLY_SOURCE")
    require(len(origins)==len(rows),"DISTILLATION_FORMAT_PROVENANCE_INVALID")
    return _run_sft_rows(rows=rows, training_scope=DIRECT_NATIVE_SCOPE if all(direct) else "VERIFIED_KB_TEACHER",
                         training_provenance={"deepseek_teacher_examples":sum(origins),"local_verified_examples":len(origins)-sum(origins),
                                              **({"teacher_models":sorted(teacher_models)} if teacher_models-{TEACHER} else {})},
                         dataset_version=dataset_version, checkpoint_dir=checkpoint_dir,
                         checkpoint_revision=checkpoint_revision, checkpoint_sha256=checkpoint_sha256,
                         output_dir=output_dir, device=device, dtype=dtype, epochs=epochs,
                         max_length=max_length, accumulation=accumulation, cpu_threads=cpu_threads,
                         seed=seed, learning_rate=learning_rate, previous_adapter=previous_adapter,
                         previous_adapter_sha256=previous_adapter_sha256,
                         holdout_rows=holdout_rows, on_step=on_step,
                         checkpoint_state=checkpoint_state, resume_checkpoint=resume_checkpoint, receipt_context=receipt_context,model_id=model_id,
                         chunked_positions=chunked_positions,retain_step_gradients=retain_step_gradients,
                         native_education_selective_logits=native_education_selective_logits)


def qualify_local_cpu_optimizer(*, checkpoint_dir, checkpoint_revision,
                                checkpoint_sha256, qualification_dir):
    """Fixed local engineering fixture; not a KB reader or teacher result.

    Never usable as a prior adapter for the teacher run. No external input,
    transmission, KB mutation, provider call or production adoption.
    """
    target = Path(qualification_dir)
    require(target.name == "qwen-cpu-optimizer-qualification-v1",
            "DISTILLATION_QUALIFICATION_PATH_INVALID")
    messages = [
        {"role": "system", "content": "検証結果を正確に報告。"},
        {"role": "user", "content": "修正済みだがCI未実行。完了か？"},
        {"role": "assistant", "content": "未完了。CIを実行し、結果を確認する。"},
    ]
    return _run_sft_rows(rows=[("local-optimizer-fixture-01", digest(messages), messages)],
                         training_scope="LOCAL_SYNTHETIC_OPTIMIZER_QUALIFICATION",
                         dataset_version="local-fixed-qualification-v1",
                         checkpoint_dir=checkpoint_dir, checkpoint_revision=checkpoint_revision,
                         checkpoint_sha256=checkpoint_sha256, output_dir=target,
                         device="cpu", dtype="float32", epochs=1, max_length=512,
                         accumulation=1, cpu_threads=6, seed=42, learning_rate=1e-4,
                         previous_adapter=None, previous_adapter_sha256=None)


def _mean_loss(model, encoded, device, *, selective_logits=False, chunked_positions=None):
    require(chunked_positions is None or (selective_logits and device=="cpu" and type(chunked_positions) is int and chunked_positions>0),
            "DISTILLATION_CHUNKED_LOGITS_CONFIG_INVALID")
    import torch
    model.eval()
    total, seen = 0.0, 0
    with torch.no_grad():
        for _, _, ids, labels in encoded:
            n = sum(v != -100 for v in labels[1:])
            inputs = torch.tensor([ids], dtype=torch.long, device=device)
            targets = torch.tensor([labels], dtype=torch.long, device=device)
            loss = (chunked_supervised_causal_loss(model, inputs, targets, positions_per_block=chunked_positions)
                    if chunked_positions is not None else supervised_causal_loss(model, inputs, targets) if selective_logits else
                    model(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                          labels=targets, use_cache=False).loss)
            value = float(loss.detach().cpu())
            require(math.isfinite(value), "DISTILLATION_NONFINITE_LOSS")
            total += value * n
            seen += n
    model.train()
    require(seen > 0, "DISTILLATION_NO_SUPERVISION")
    return total / seen


def summarize_step_performance(samples, *, optimizer_steps, supervised_tokens, resumed):
    """Measured work of this invocation only, not historical checkpoint time."""
    observed = len(samples)
    def quantile(field, fraction):
        values = sorted(s[field] for s in samples)
        return values[max(0, math.ceil(len(values)*fraction)-1)] if values else None
    wall = sum(s["wall_s"] for s in samples)
    tokens = sum(s["supervised_tokens"] for s in samples)
    return {"scope": "CURRENT_INVOCATION", "resumed": resumed,
            "measured_steps": observed, "prior_steps": optimizer_steps-observed,
            "measured_supervised_tokens": tokens,
            "prior_supervised_tokens": supervised_tokens-tokens,
            "measured_input_tokens": sum(s["input_tokens"] for s in samples),
            "step_wall_s": wall, "step_p50_s": quantile("wall_s", .50),
            "step_p95_s": quantile("wall_s", .95),
            "compute_s": sum(s["compute_s"] for s in samples),
            "checkpoint_s": sum(s["checkpoint_s"] for s in samples),
            "step_artifact_s": sum(s["step_artifact_s"] for s in samples),
            "supervised_tokens_per_s": tokens/wall if wall > 0 else None}


def public_cpu_generation_fast_path(model_id, device, training_scope, *, dataset_version=None,native_education_selective_logits=False):
    """Preserve legacy jobs; explicitly bound native education uses the same exact loss."""
    return model_id == MODEL and device == "cpu" and (
        training_scope == DIRECT_NATIVE_SCOPE or
        (native_education_selective_logits is True and training_scope=="VERIFIED_KB_TEACHER"
         and isinstance(dataset_version,str) and dataset_version.startswith("native-education-")))


def _run_sft_rows(*, rows, training_scope, dataset_version, checkpoint_dir,
                  checkpoint_revision, checkpoint_sha256, output_dir, device, dtype,
                  epochs, max_length, accumulation, cpu_threads, seed, learning_rate,
                  previous_adapter, previous_adapter_sha256, holdout_rows=None, on_step=None,
                  checkpoint_state=None, resume_checkpoint=False, receipt_context=None,model_id=MODEL,training_provenance=None,chunked_positions=None,retain_step_gradients=True,native_education_selective_logits=False):
    long_native = (model_id == MODEL and device == "cpu" and
                   (training_scope == DIRECT_NATIVE_SCOPE or
                    (training_scope == "VERIFIED_KB_TEACHER" and dataset_version.startswith("native-education-"))))
    require(type(native_education_selective_logits) is bool and
            (not native_education_selective_logits or
             (model_id==MODEL and device=="cpu" and training_scope=="VERIFIED_KB_TEACHER"
              and dataset_version.startswith("native-education-") and previous_adapter is not None)),
            "DISTILLATION_EDUCATION_FAST_PATH_INVALID")
    require((chunked_positions is None and type(max_length) is int and max_length <= NATIVE_LEGACY_SEQUENCE_LIMIT)
            or (long_native and type(max_length) is int and max_length > NATIVE_LEGACY_SEQUENCE_LIMIT
                and type(chunked_positions) is int and chunked_positions == NATIVE_CHUNKED_POSITIONS),
            "DISTILLATION_CHUNKED_LOGITS_CONFIG_INVALID")
    require(device in ("cpu", "cuda") and dtype in ("bfloat16", "float32")
            and type(epochs) is int and 1 <= epochs <= 20
            and type(max_length) is int and 16 <= max_length
            and type(accumulation) is int and 1 <= accumulation <= 64
            and type(cpu_threads) is int and 1 <= cpu_threads <= 6
            and type(seed) is int and 0 <= seed < 2**32
            and type(learning_rate) in (int, float) and 0 < learning_rate <= .001,
            "DISTILLATION_CONFIG_INVALID")
    started = time.perf_counter()
    cpu_started = time.process_time()
    phases = {}
    root, target = Path(checkpoint_dir), Path(output_dir)
    require(target.parent.is_dir() and not target.exists() and not target.is_symlink(),
            "DISTILLATION_OUTPUT_PATH_INVALID")
    verify_checkpoint(root, checkpoint_revision, checkpoint_sha256,model_id)
    if chunked_positions is not None:
        require(max_length <= native_context_limit(root, checkpoint_sha256),
                "DISTILLATION_SEQUENCE_BUDGET_EXCEEDED")
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM
    model_class=Qwen3_5ForCausalLM
    if model_id==CODER_MODEL:
        from transformers import Qwen2ForCausalLM
        model_class=Qwen2ForCausalLM
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    require(device != "cuda" or torch.cuda.is_available(), "DISTILLATION_GPU_UNAVAILABLE")
    require(device != "cuda" or dtype != "bfloat16" or torch.cuda.is_bf16_supported(),
            "DISTILLATION_BF16_UNAVAILABLE")
    torch.set_num_threads(cpu_threads)
    torch.manual_seed(seed)
    phase_started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    encoded,holdout = encode_training_and_holdout(tokenizer,rows,holdout_rows,
                                                   max_length,checkpoint_revision,checkpoint_sha256,model_id)
    phases["tokenizer_and_encoding_s"] = time.perf_counter()-phase_started
    phase_started = time.perf_counter()
    model, info = model_class.from_pretrained(root, local_files_only=True,
                    use_safetensors=True, dtype=getattr(torch, dtype), output_loading_info=True)
    require(not info.get("missing_keys") and not info.get("mismatched_keys")
            and not info.get("error_msgs"), "DISTILLATION_BASE_WEIGHTS_INCOMPLETE")
    model.config.use_cache = False
    if previous_adapter is not None:
        prior = Path(previous_adapter)
        require(isinstance(previous_adapter_sha256, dict)
                and set(previous_adapter_sha256) == {"adapter_config.json", "adapter_model.safetensors"}
                and all((prior / f).is_file() and not (prior / f).is_symlink()
                        and isinstance(s, str) and HASH.fullmatch(s)
                        and file_digest(prior / f) == s for f, s in previous_adapter_sha256.items()),
                "DISTILLATION_PRIOR_ADAPTER_HASH_MISMATCH")
        cfg = json.loads((prior / "adapter_config.json").read_text(encoding="utf-8"))
        prior_receipt = json.loads((prior / "training-result.json").read_text(encoding="utf-8"))
        require(prior_receipt.get("training_scope") in ("VERIFIED_KB_TEACHER", "INDEPENDENT_SYNTHETIC_TEACHER", DIRECT_NATIVE_SCOPE)
                and prior_receipt.get("artifact_sha256") == previous_adapter_sha256
                and prior_receipt.get("checkpoint_revision") == checkpoint_revision
                and (model_id==MODEL or prior_receipt.get("model")==model_id),
                "DISTILLATION_PRIOR_SCOPE_INVALID")
        require(cfg.get("base_model_name_or_path") == model_id and cfg.get("revision") == checkpoint_revision,
                "DISTILLATION_PRIOR_BASE_MISMATCH")
        model = PeftModel.from_pretrained(model, prior, is_trainable=True)
    else:
        require(previous_adapter_sha256 is None, "DISTILLATION_PRIOR_ADAPTER_INVALID")
        model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM,
                         r=16, lora_alpha=32, lora_dropout=.05, target_modules="all-linear", bias="none"))
    model.to(device)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.train()
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    require(all(any(part in n for n in names) for part in (("q_proj","k_proj","v_proj","gate_proj") if model_id==CODER_MODEL else ("q_proj", "in_proj_qkv", "gate_proj"))),
            "DISTILLATION_HYBRID_LORA_TARGET_INVALID")
    phases["model_and_adapter_setup_s"] = time.perf_counter()-phase_started
    phase_started = time.perf_counter()
    selective_logits = (public_cpu_generation_fast_path(model_id, device, training_scope,
                         dataset_version=dataset_version,native_education_selective_logits=native_education_selective_logits)
                        or chunked_positions is not None)
    holdout_before = _mean_loss(model, holdout, device, selective_logits=selective_logits,
                                chunked_positions=chunked_positions) if holdout else None
    phases["holdout_before_s"] = time.perf_counter()-phase_started if holdout else None
    checkpoint = None
    if checkpoint_state is not None:
        require(isinstance(checkpoint_state, dict) and set(checkpoint_state) == {"root", "writer_id", "epoch", "assert_current"},
                "DISTILLATION_CHECKPOINT_OWNER_REQUIRED")
        checkpoint = OptimizerCheckpoint(**checkpoint_state, binding={"model": model_id,
            "checkpoint_revision": checkpoint_revision, "checkpoint_sha256": checkpoint_sha256,
            "training_scope": training_scope, "dataset_version": dataset_version,
            "encoded_digest": digest(encoded), "holdout_digest": digest(holdout),
            "output_dir": str(target.resolve()), "device": device, "dtype": dtype,
            "max_length": max_length, "epochs": epochs, "accumulation": accumulation,
            "seed": seed, "learning_rate": learning_rate, "cpu_threads": cpu_threads,
            "previous_adapter_sha256": previous_adapter_sha256,
            **({"chunked_positions": chunked_positions} if chunked_positions is not None else {}),
            **({"native_education_selective_logits":True} if native_education_selective_logits else {})})
    step_samples = []
    phase_started = time.perf_counter()
    metrics = optimize(model, encoded, device=device, epochs=epochs, accumulation=accumulation,
                       seed=seed, learning_rate=learning_rate, on_step=on_step,
                       checkpoint=checkpoint, resume_checkpoint=resume_checkpoint,
                       step_observer=step_samples.append, selective_logits=selective_logits,
                       chunked_positions=chunked_positions,retain_step_gradients=retain_step_gradients)
    phases["optimizer_invocation_s"] = time.perf_counter()-phase_started
    phase_started = time.perf_counter()
    holdout_after = _mean_loss(model, holdout, device, selective_logits=selective_logits,
                               chunked_positions=chunked_positions) if holdout else None
    phases["holdout_after_s"] = time.perf_counter()-phase_started if holdout else None
    if holdout:
        metrics = {**metrics, "holdout_loss_before": holdout_before, "holdout_loss_after": holdout_after,
                   "holdout_examples": [{"case_id": case, "example_digest": sha} for case, sha, _, _ in holdout]}
    phase_started = time.perf_counter()
    stage = Path(tempfile.mkdtemp(prefix=".distill-", dir=target.parent))
    try:
        for cfg in model.peft_config.values():
            cfg.base_model_name_or_path, cfg.revision = model_id, checkpoint_revision
        model.save_pretrained(stage, safe_serialization=True)
        artifacts = {name: file_digest(stage / name)
                     for name in ("adapter_config.json", "adapter_model.safetensors")}
        phases["final_adapter_save_and_hash_s"] = time.perf_counter()-phase_started
        lengths = sorted(len(row[2]) for row in encoded)
        performance = {**summarize_step_performance(step_samples,
            optimizer_steps=metrics["optimizer_steps"], supervised_tokens=metrics["supervised_tokens"],
            resumed=resume_checkpoint), "phase_seconds": phases,
            "loss_mode": ("chunked_supervised_logits_v1" if chunked_positions is not None else
                          "supervised_logits_v1" if selective_logits else "full_logits_v1"),
            **({"positions_per_block": chunked_positions} if chunked_positions is not None else {}),
            "elapsed_before_manifest_s": time.perf_counter()-started,
            "process_cpu_s": time.process_time()-cpu_started,
            "process_lifetime_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "train_examples": len(lengths), "sequence_tokens_min": lengths[0],
            "sequence_tokens_p50": lengths[math.ceil(len(lengths)*.50)-1],
            "sequence_tokens_p95": lengths[math.ceil(len(lengths)*.95)-1],
            "sequence_tokens_max": lengths[-1]}
        report = {"schema": "gace.qwen-lora-result.v1", "model": model_id,
                  "training_scope": training_scope,
                  "teacher_model": (next(iter(training_provenance["teacher_models"])) if len(training_provenance.get("teacher_models", [])) == 1
                                    else None if "teacher_models" in training_provenance else TEACHER)
                                   if training_provenance and training_provenance["deepseek_teacher_examples"]>0 else None,
                  "training_provenance":training_provenance,
                  "checkpoint_revision": checkpoint_revision, "checkpoint_sha256": checkpoint_sha256,
                  "dataset_version": dataset_version,
                  "examples": [{"case_id": case, "example_digest": sha} for case, sha, _, _ in encoded],
                  "device": device, "dtype": dtype, "epochs": epochs, "seed": seed,
                  "max_length": max_length, "accumulation": accumulation, "learning_rate": learning_rate,
                  **metrics, "performance": performance, "artifact_sha256": artifacts,
                  "previous_adapter_sha256": previous_adapter_sha256,
                  "independent_quality_status": (
                      "HOLDOUT_LOSS_REDUCED" if holdout and holdout_after < holdout_before
                      else "HOLDOUT_LOSS_NOT_REDUCED" if holdout else "NOT_EVALUATED"),
                  "production_adopted": False}
        if receipt_context is not None:
            require(training_scope in ("VERIFIED_KB_TEACHER",DIRECT_NATIVE_SCOPE) and checkpoint is not None,
                    "DISTILLATION_RECEIPT_WRITER_REQUIRED")
            report["owner_run_binding"]=receipt_context
        (stage / "training-result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if receipt_context is not None:
            publish_training_receipt(stage,report,receipt_context,checkpoint_state)
        # Owner serializes immutable run IDs. Do not replace an existing run.
        require(not target.exists(), "DISTILLATION_OUTPUT_ALREADY_EXISTS")
        if checkpoint is not None:
            checkpoint._fence()
        os.rename(stage, target)
        _fsync_dir(target.parent)
        return report
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
