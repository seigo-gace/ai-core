"""DeepSeek text inference through existing Vault and shared AI Core Gate.
No provider API key leaves Vault. No external model owns local residency.
"""
import http.client
from decimal import Decimal
from urllib.parse import quote
import hmac
import json
import math
import os
import stat
import threading
import time
from http.server import BaseHTTPRequestHandler
if __package__:
    from .teacher_accounting import AccountingError, ProviderReceipt, digest, ident, money, sha, validate_teacher_coverage
else:
    from teacher_accounting import AccountingError, ProviderReceipt, digest, ident, money, sha, validate_teacher_coverage

REMOTE_PORT = 18186
MODEL_ID = "deepseek/deepseek-v4.1-flash-1017"
MAX_INPUT_BYTES = 128 * 1024
MAX_OUTPUT_TOKENS = 4096
MAX_VAULT_BYTES = 4 * 1024 * 1024
PROVIDER_URL = "https://openrouter.ai/api/v1/chat/completions"


class RemoteGateError(Exception):
    def __init__(self, status, code):
        super().__init__(code)
        self.status = status
        self.code = code


def read_caller_token(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "r", encoding="utf-8") as stream:
        info = os.fstat(stream.fileno())
        mode = stat.S_IMODE(info.st_mode)
        # The existing Vault runs as UID 1000 while the capability-stripped
        # Gate runs as UID 0. Use only a verified owner-private group read
        # grant for this dedicated caller file, never DAC override/admin token.
        if (not stat.S_ISREG(info.st_mode) or mode not in (0o600, 0o640) or
                (mode == 0o640 and info.st_gid not in set(os.getgroups()) | {os.getegid()})):
            raise ValueError("CALLER_FILE_INVALID")
        expected = [os.environ.get("AI_CORE_CALLER_FILE_EXPECTED_" + field)
                    for field in ("UID", "GID", "MODE")]
        if any(value is not None for value in expected):
            uid, gid, expected_mode = expected
            if (uid is None or gid is None or expected_mode not in ("0600", "0640")
                    or not uid.isascii() or not uid.isdecimal()
                    or not gid.isascii() or not gid.isdecimal()
                    or len(uid) > 10 or len(gid) > 10):
                raise ValueError("CALLER_FILE_EXPECTATION_INVALID")
            if (info.st_uid, info.st_gid, mode) != (int(uid), int(gid), int(expected_mode, 8)):
                raise ValueError("CALLER_FILE_METADATA_MISMATCH")
        # A private 0600 file must belong to this process; group membership
        # cannot make it readable to a different UID.
        if mode == 0o600 and info.st_uid != os.geteuid():
            raise ValueError("CALLER_FILE_OWNER_MISMATCH")
        token = stream.read(1025).strip()
    if not 24 <= len(token) <= 1024 or "\n" in token or "\r" in token:
        raise ValueError("CALLER_TOKEN_INVALID")
    return token


def validate_completion(body):
    fields = {"model", "messages", "max_tokens", "temperature", "stream", "response_format"}
    if not isinstance(body, dict) or set(body) != fields:
        raise RemoteGateError(400, "REMOTE_REQUEST_FIELDS_INVALID")
    if body["model"] != MODEL_ID:
        raise RemoteGateError(422, "REMOTE_MODEL_IDENTITY_MISMATCH")
    if (type(body["max_tokens"]) is not int or not 1 <= body["max_tokens"] <= MAX_OUTPUT_TOKENS
            or type(body["temperature"]) not in (int, float) or body["temperature"] != 0
            or body["stream"] is not False or body["response_format"] != {"type": "json_object"}):
        raise RemoteGateError(422, "REMOTE_REQUEST_PARAMETERS_INVALID")
    messages = body["messages"]
    if (not isinstance(messages, list) or len(messages) != 2 or
            any(not isinstance(m, dict) or set(m) != {"role", "content"} or
                m["role"] != role or not isinstance(m["content"], str) or not m["content"].strip()
                for m, role in zip(messages, ("system", "user")))):
        raise RemoteGateError(422, "REMOTE_MESSAGES_INVALID")
    # OpenRouter routes only to distillation-compatible providers; do not
    # silently widen provider or price policy or retry ambiguous paid calls.
    # This teacher is a reasoning model. Hidden reasoning spends the output
    # budget and comes back with an empty observable answer, which the Gate
    # must reject. Ask for no reasoning so the JSON answer is the completion.
    return {**body, "reasoning": {"effort": "none"}, "provider": {
        "enforce_distillable_text": True, "data_collection": "deny",
        "require_parameters": True, "allow_fallbacks": False,
        "max_price": {"prompt": 0.20, "completion": 1.0},
    }}


def vault_completion(caller_token, body):
    payload = {
        "secret_id": "openrouter-api-key", "consumer": "ai-core",
        "url": PROVIDER_URL, "method": "POST",
        "secret_header": "authorization", "secret_prefix": "Bearer ",
        "headers": {"content-type": "application/json"}, "body": body,
    }
    return _vault_request(caller_token,payload)


def _vault_request(caller_token,payload,*,pending_statuses=()):
    conn = http.client.HTTPConnection("127.0.0.1", 8791, timeout=25)
    try:
        conn.request("POST", "/internal/v1/actions/http",
                     body=json.dumps(payload).encode("utf-8"),
                     headers={"Authorization": "Bearer " + caller_token,
                              "Content-Type": "application/json"})
        response = conn.getresponse()
        raw = response.read(MAX_VAULT_BYTES + 1)
        if len(raw) > MAX_VAULT_BYTES:
            raise RemoteGateError(502, "REMOTE_VAULT_RESPONSE_TOO_LARGE")
        if response.status != 200:
            # Only the exact documented local Vault policy error is exposed.
            # Never forward provider error bodies or assume an unpaid outcome.
            if response.status==403:
                try:
                    failure=json.loads(raw)
                except (ValueError,UnicodeError):
                    failure=None
                if (isinstance(failure,dict) and isinstance(failure.get("error"),dict)
                        and failure["error"].get("code")=="AI_CORE_PROVIDER_SCOPE_DENIED"):
                    raise RemoteGateError(502,"REMOTE_VAULT_PROVIDER_SCOPE_DENIED")
            if response.status in (401,403):
                raise RemoteGateError(502,"REMOTE_VAULT_AUTHORIZATION_DENIED")
            raise RemoteGateError(504 if response.status == 504 else 502,
                                  "REMOTE_VAULT_REQUEST_FAILED")
        envelope = json.loads(raw)
        if not isinstance(envelope, dict) or not isinstance(envelope.get("provider"), dict):
            raise RemoteGateError(502, "REMOTE_VAULT_RESPONSE_INVALID")
        provider = envelope["provider"]
        status = provider.get("status")
        if status in pending_statuses:
            return None
        if status != 200 or provider.get("ok") is not True:
            if status == 402:
                raise RemoteGateError(402,"REMOTE_PROVIDER_CREDIT_EXHAUSTED")
            if status in (401,403):
                raise RemoteGateError(502,"REMOTE_PROVIDER_AUTHORIZATION_DENIED")
            raise RemoteGateError(429 if status == 429 else 502, "REMOTE_PROVIDER_REQUEST_FAILED")
        return json.loads(provider["body"], parse_float=Decimal)
    except (TimeoutError,):
        raise RemoteGateError(504, "REMOTE_PROVIDER_OUTCOME_UNKNOWN") from None
    except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException):
        raise RemoteGateError(502, "REMOTE_TRANSPORT_OUTCOME_UNKNOWN") from None
    finally:
        conn.close()


def vault_generation_metadata(caller_token,generation):
    # Official OpenRouter GET generation metadata only; no prompt/content
    # endpoint and never retry a paid completion to recover a receipt.
    if not ident(generation):
        raise RemoteGateError(422,"REMOTE_GENERATION_ID_REQUIRED")
    payload={"secret_id":"openrouter-api-key","consumer":"ai-core",
             "url":"https://openrouter.ai/api/v1/generation?id="+quote(generation,safe=""),
             "method":"GET","secret_header":"authorization","secret_prefix":"Bearer ",
             "headers":{"content-type":"application/json"}}
    return _vault_request(caller_token,payload,pending_statuses=(404,429))


def reconcile_known_generation(ledger,effect_id,caller_token,transport=vault_generation_metadata):
    # Owner-side only; the public inference handler exposes no reconciliation
    # mutation. A missing generation ID cannot be fabricated from balances.
    c=ledger.reconciliation_context(effect_id)
    if c["state"]=="SETTLED":
        return ledger.receipt_status(effect_id)
    if c["origin"]=="legacy":
        raise AccountingError("TEACHER_RECONCILE_LEGACY_EVIDENCE_REQUIRED")
    if not ident(c["generation"]):
        raise AccountingError("TEACHER_RECONCILE_GENERATION_UNKNOWN")
    def reader(e,g):
        value=transport(caller_token,g)
        if value is None:return None
        data=value.get("data") if isinstance(value,dict) else None
        if not isinstance(data,dict) or data.get("id")!=g:
            raise AccountingError("TEACHER_RECONCILE_BINDING_INVALID")
        provider,model=data.get("provider_name"),data.get("model")
        if not ident(provider) or not isinstance(model,str) or not model or (provider,model)!=(c["provider"],c["model"]):
            raise AccountingError("TEACHER_RECONCILE_BINDING_INVALID")
        _,charge=money(data.get("total_cost"))
        proof=digest({"generation":g,"provider":provider,"model":model,"charge":charge})
        return ProviderReceipt(e,c["request_digest"],c["route_digest"],g,provider,model,charge,proof)
    ledger.reconcile(effect_id,reader)
    return ledger.receipt_status(effect_id)


class TeacherReconciliation:
    """Existing Gate maintenance, one old effect at a time.
    Only provider metadata GET or the pinned historical owner callback.
    No new completion, credential, ledger initialization or hold release on
    a missing response. Neither caller-supplied IDs nor new grants are used.
    """
    def __init__(self,owner,caller_token,*,transport=vault_generation_metadata,clock=time.monotonic,interval=60):
        self.owner=owner;self.caller_token=caller_token
        self.transport=transport;self.clock=clock;self.interval=interval
        self.after="";self.next_poll=0;self.thread=None

    def run_once(self):
        ledger=self.owner.ledger
        legacy=getattr(self.owner,"read_legacy_receipt",None)
        selected=ledger.next_reconcilable_effect(self.after,include_legacy=callable(legacy))
        if selected is None:return False
        effect_id,origin=selected
        self.after=effect_id
        if origin=="legacy":
            ledger.reconcile(effect_id,legacy)
        else:
            reconcile_known_generation(ledger,effect_id,self.caller_token,self.transport)
        return ledger.receipt_status(effect_id)["state"]=="SETTLED"

    def _maintain(self):
        try:
            self.run_once()
        except Exception as error:
            # Avoid leaking provider payloads, identifiers or private evidence.
            # Pending/failed reconciliation keeps the hold and the next effect
            # can proceed on the next normal maintenance tick.
            code=str(error) if isinstance(error,AccountingError) else getattr(error,"code",None)
            import re
            safe=code if isinstance(code,str) and re.fullmatch("[A-Z0-9_]{1,100}",code) else "TEACHER_RECONCILE_PENDING"
            print("AI_CORE_TEACHER_RECONCILE="+safe,flush=True)

    def poll(self):
        if self.thread is not None and self.thread.is_alive():return
        now=self.clock()
        if now<self.next_poll:return
        self.next_poll=now+self.interval
        self.thread=threading.Thread(target=self._maintain,daemon=True,name="teacher-accounting-reconcile")
        self.thread.start()


def normalize_completion(value):
    if not isinstance(value, dict) or value.get("model") != MODEL_ID:
        raise RemoteGateError(502, "REMOTE_RESPONSE_MODEL_MISMATCH")
    choices = value.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise RemoteGateError(502, "REMOTE_RESPONSE_CHOICES_INVALID")
    choice = choices[0]
    message = choice.get("message")
    if (not isinstance(message, dict) or message.get("tool_calls") or
            not isinstance(message.get("content"), str) or not message["content"].strip() or
            choice.get("finish_reason") != "stop"):
        raise RemoteGateError(502, "REMOTE_RESPONSE_INCOMPLETE")
    usage = value.get("usage", {})
    if not isinstance(usage, dict):
        raise RemoteGateError(502, "REMOTE_USAGE_INVALID")
    safe_usage = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens", "cost"):
        v = usage.get(key)
        if key != "cost":
            if type(v) is int and v >= 0:
                safe_usage[key] = v
        elif type(v) in (int, float, Decimal) and math.isfinite(v) and v >= 0:
            safe_usage[key] = float(v)
    # Keep real candidate and accounting only. Never relay raw reasoning,
    # provider metadata, error text, credentials, or tool execution.
    return {"model": MODEL_ID, "choices": [{"index": 0, "finish_reason": "stop",
             "message": {"role": "assistant", "content": message["content"]}}],
            "usage": safe_usage}


def project_complete_answer(value):
    """Only the established public answer projection, never hidden reasoning."""
    try:
        result=normalize_completion(value)
        if len(json.dumps(result,ensure_ascii=False,allow_nan=False).encode("utf-8"))>1024*1024:
            return None
        return result
    except (RemoteGateError,ValueError,TypeError,OverflowError):
        return None


def validate_case_teacher_packet(packet):
    # Local transport only. This is a request for owner authorization, not
    # permission to send. The paid owner must check its independent proof.
    fields={"schema","effect_id","binding","baseline_result_digest","source_input_digest",
            "source_rights_digest","request_digest","data_class","paid_execution_authorized",
            "student_disclosure_authorized","training_execution_authorized","request"}
    if not isinstance(packet,dict):
        raise RemoteGateError(422,"REMOTE_CASE_PACKET_INVALID")
    version=packet.get("schema")
    if version=="gace.ai-core.case-teacher-request/v3":
        # A direct teacher answer contains only the admitted original exercise.
        # It still needs the very same independent paid-owner disclosure.
        fields=fields-{"baseline_result_digest"}
        if (set(packet)!=fields or packet.get("data_class")!="LOCAL_ONLY"
                or any(packet.get(k) is not False for k in ("paid_execution_authorized",
                     "student_disclosure_authorized","training_execution_authorized"))
                or not all(sha(packet.get(k)) for k in ("source_input_digest","source_rights_digest","request_digest"))):
            raise RemoteGateError(422,"REMOTE_CASE_PACKET_INVALID")
        binding=packet.get("binding")
        if (not isinstance(binding,dict) or set(binding)!={"asset_id","case_id","review_sha256","target_model"}
                or not ident(binding["asset_id"]) or not ident(binding["case_id"])
                or not sha(binding["review_sha256"])
                or binding["target_model"] not in ("Qwen/Qwen3.5-4B","Qwen/Qwen2.5-Coder-7B-Instruct")):
            raise RemoteGateError(422,"REMOTE_CASE_PACKET_INVALID")
        body=validate_completion(packet["request"])
        if (digest(body)!=packet["request_digest"]
                or packet["effect_id"]!="case-teacher-direct-"+digest(["direct-teacher-v1",binding,packet["request_digest"]])):
            raise RemoteGateError(409,"REMOTE_CASE_REQUEST_MISMATCH")
        return body
    if version=="gace.ai-core.case-teacher-request/v2":
        fields=fields|{"recoach"}
    if (set(packet)!=fields
            or version not in ("gace.ai-core.case-teacher-request/v1","gace.ai-core.case-teacher-request/v2")
            or packet["data_class"]!="LOCAL_ONLY"
            or any(packet[k] is not False for k in ("paid_execution_authorized",
                  "student_disclosure_authorized","training_execution_authorized"))
            or not all(sha(packet[k]) for k in ("baseline_result_digest","source_input_digest",
                      "source_rights_digest","request_digest"))
            or not isinstance(packet["binding"],dict)
            or not ident(packet["binding"].get("asset_id"))
            or not ident(packet["binding"].get("case_id"))
            or not sha(packet["binding"].get("review_sha256"))):
        raise RemoteGateError(422,"REMOTE_CASE_PACKET_INVALID")
    identity=["case-guidance-v1",packet["baseline_result_digest"]]
    if version=="gace.ai-core.case-teacher-request/v2":
        lineage=packet["recoach"]
        if (not isinstance(lineage,dict) or set(lineage)!={"parent_effect_id","parent_receipt_digest",
                    "parent_candidate_digest","parent_revision_result_digest","feedback_digest"}
                or not ident(lineage["parent_effect_id"]) or not lineage["parent_effect_id"].startswith("case-teacher-")
                or len(lineage["parent_effect_id"])!=len("case-teacher-")+64
                or not sha(lineage["parent_effect_id"][len("case-teacher-"):])
                or lineage["parent_effect_id"]==packet["effect_id"]
                or not all(sha(lineage[k]) for k in ("parent_receipt_digest","parent_candidate_digest","parent_revision_result_digest","feedback_digest"))):
            raise RemoteGateError(422,"REMOTE_CASE_RECOACH_LINEAGE_INVALID")
        identity=["case-guidance-v2",packet["baseline_result_digest"],lineage]
    if packet["effect_id"]!="case-teacher-"+digest(identity):
        raise RemoteGateError(422,"REMOTE_CASE_PACKET_INVALID")
    body=validate_completion(packet["request"])
    if digest(body)!=packet["request_digest"]:
        raise RemoteGateError(409,"REMOTE_CASE_REQUEST_MISMATCH")
    return body


def make_remote_handler(api_key, caller_token, transport=vault_completion, *, paid_owner=None, kb_coverage_reader=None):
    # KB lookup is read-only and independent of paid teacher admission.
    # The authenticated owner callback must return the same verified receipt.
    # It cannot authorize external dispatch or alter the paid ledger.
    if kb_coverage_reader is not None and not callable(kb_coverage_reader):
        raise ValueError("TEACHER_COVERAGE_OWNER_INVALID")
    coverage_reader=(paid_owner.read_coverage
                     if paid_owner is not None and callable(paid_owner.read_coverage)
                     else kb_coverage_reader)
    # No additional scheduling authority: one bounded outbound call at a time,
    # fail fast while busy, and let the existing caller own scheduling.
    busy = threading.BoundedSemaphore(1)
    class Handler(BaseHTTPRequestHandler):
        server_version = "AICoreRemoteGate/1"
        def log_message(self, *_):
            return
        def send_json(self, status, body):
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        def auth(self):
            if not hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + api_key):
                raise RemoteGateError(401, "UNAUTHORIZED")
        def do_GET(self):
            try:
                if self.path == "/health":
                    self.send_json(200, {"status": "ok", "gate_model": "deepseek",
                                         "provider_verified": False})
                    return
                self.auth()
                if self.path == "/internal/teacher/coverage":
                    if coverage_reader is None:
                        raise RemoteGateError(503,"TEACHER_COVERAGE_OWNER_NOT_CONNECTED")
                    need=self.headers.get("X-AI-Core-Need-Digest","")
                    try:
                        from re import fullmatch
                        if not fullmatch("[a-f0-9]{64}",need):
                            raise RemoteGateError(422,"TEACHER_COVERAGE_NEED_INVALID")
                        result=validate_teacher_coverage(need,coverage_reader(need))
                    except AccountingError as error:
                        raise RemoteGateError(409,str(error)) from None
                    except (OSError,ValueError,TypeError):
                        raise RemoteGateError(503,"TEACHER_COVERAGE_OWNER_UNAVAILABLE") from None
                    self.send_json(200,result)
                    return
                if self.path == "/internal/teacher/receipt":
                    if paid_owner is None:
                        raise RemoteGateError(503,"REMOTE_PAID_OWNER_NOT_CONNECTED")
                    try:
                        result=paid_owner.ledger.receipt_readback(self.headers.get("X-AI-Core-Effect-Id",""))
                    except AccountingError as error:
                        raise RemoteGateError(409,str(error)) from None
                    self.send_json(200,result)
                    return
                if self.path != "/v1/models":
                    raise RemoteGateError(404, "NOT_FOUND")
                self.send_json(200, {"object": "list", "data": [{"object": "model", "id": MODEL_ID}]})
            except RemoteGateError as error:
                self.send_json(error.status, {"error": {"code": error.code}})
        def do_POST(self):
            try:
                self.auth()
                if self.path not in ("/v1/chat/completions","/internal/teacher/result","/internal/teacher/case"):
                    raise RemoteGateError(404, "NOT_FOUND")
                is_case=self.path=="/internal/teacher/case"
                if self.headers.get("X-AI-Core-Data-Class") != ("LOCAL_ONLY" if is_case else "SYNTHETIC_QUALIFICATION"):
                    raise RemoteGateError(403, "REMOTE_DATA_CLASS_NOT_ADMITTED")
                length = self.headers.get("Content-Length", "")
                if self.headers.get("Transfer-Encoding") or not length.isascii() or not length.isdecimal():
                    raise RemoteGateError(400, "REMOTE_REQUEST_LENGTH_INVALID")
                size = int(length)
                if not 0 < size <= MAX_INPUT_BYTES:
                    raise RemoteGateError(413, "REMOTE_REQUEST_TOO_LARGE")
                try:
                    self.connection.settimeout(8)
                    raw = self.rfile.read(size)
                    if len(raw) != size:
                        raise ValueError("SHORT_BODY")
                    parsed=json.loads(raw)
                    body=validate_case_teacher_packet(parsed) if is_case else validate_completion(parsed)
                except (ValueError, UnicodeError, OSError):
                    raise RemoteGateError(400, "REMOTE_REQUEST_JSON_INVALID") from None
                if self.path=="/internal/teacher/result":
                    # Exact request readback on the same auth/data-class
                    # boundary. Never call transport or acquire paid capacity.
                    if paid_owner is None:
                        raise RemoteGateError(503,"REMOTE_PAID_OWNER_NOT_CONNECTED")
                    effect_id=self.headers.get("X-AI-Core-Effect-Id","")
                    try:
                        result=paid_owner.ledger.read_completion(effect_id,body)
                        receipt=paid_owner.ledger.receipt_readback(effect_id)
                    except AccountingError as error:
                        raise RemoteGateError(409,str(error)) from None
                    result["id"]=receipt["generation"]
                    result["teacher_receipt"]=receipt
                    self.send_json(200,result)
                    return
                if not busy.acquire(blocking=False):
                    raise RemoteGateError(429, "REMOTE_BUSY")
                try:
                    if paid_owner is None:
                        raise RemoteGateError(503,"REMOTE_PAID_OWNER_NOT_CONNECTED")
                    effect_id=self.headers.get("X-AI-Core-Effect-Id","")
                    if is_case and effect_id!=parsed["effect_id"]:
                        raise RemoteGateError(409,"REMOTE_CASE_EFFECT_MISMATCH")
                    if not is_case and effect_id.startswith("case-teacher-"):
                        raise RemoteGateError(403,"REMOTE_CASE_PACKET_REQUIRED")
                    try:
                        value=paid_owner.execute(effect_id,body,lambda: transport(caller_token,body),
                                                 project_completion=project_complete_answer,
                                                 case_packet=parsed if is_case else None)
                    except AccountingError as error:
                        code=str(error)
                        raise RemoteGateError(402 if code in ("TEACHER_BUDGET_UNKNOWN","TEACHER_BUDGET_EXHAUSTED") else 409,code) from None
                    # Return the very same durable projection that recovery
                    # would read. Incomplete answers remain billed but unavailable.
                    try:
                        result=paid_owner.ledger.read_completion(effect_id,body)
                    except AccountingError as error:
                        raise RemoteGateError(502,str(error)) from None
                    # Only an accounting-verified generation ID reaches callers.
                    result["id"]=value["id"]
                    try:
                        receipt=paid_owner.ledger.receipt_readback(effect_id)
                    except AccountingError as error:
                        raise RemoteGateError(409,str(error)) from None
                    if receipt["state"]!="SETTLED" or receipt["generation"]!=result["id"]:
                        raise RemoteGateError(409,"TEACHER_RECEIPT_BINDING_MISMATCH")
                    result["teacher_receipt"]=receipt
                finally:
                    busy.release()
                self.send_json(200, result)
            except RemoteGateError as error:
                self.send_json(error.status, {"error": {"code": error.code}})
    return Handler
