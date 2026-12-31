#!/usr/bin/env python3
"""Local, per-model OpenAI-compatible gates for existing AI Core Compose services.

No Docker commands run at import or validation time. The legacy 18080
router is retired; inference enters only the exclusive model Gate.
"""
import argparse
import contextlib
from collections import deque
import hashlib
import fcntl
import hmac
import http.client
from http.client import HTTPException as UpstreamHTTPException
from http.client import HTTPConnection as UpstreamConnection
import json
import math
import os
import re
import secrets
import socket
import select
import errno
import stat
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import yaml

if __package__:
    from .model_lane_resources import (LANE_RESOURCE_FIELDS, inspect_identity as lane_inspect_identity,
        snapshot as lane_resource_snapshot, interval as lane_resource_interval, validate_receipt as validate_lane_receipt)
else:
    from model_lane_resources import (LANE_RESOURCE_FIELDS, inspect_identity as lane_inspect_identity,
        snapshot as lane_resource_snapshot, interval as lane_resource_interval, validate_receipt as validate_lane_receipt)

try:
    from runtime.model_context_capacity import measured_context_capacity
except ModuleNotFoundError as error:
    if error.name not in ("runtime", "runtime.model_context_capacity"):
        raise
    from model_context_capacity import measured_context_capacity

DEFAULT_POLICY = Path(__file__).with_name('model-policy.yaml')
MAX_REQUEST_BYTES = 1024 * 1024
MAX_RESPONSE_BYTES = 16 * 1024 * 1024
ADMISSION_ISSUE_SECONDS = 60
ADMISSION_FUTURE_SECONDS = 5
ADMISSION_TRACK_LIMIT = 512
ADMISSION_CANCEL_SCHEMA = 'gace.ai-core.admission-cancel/v1'
# This is a startup-file fingerprint, not bytecode or image attestation.
# Opt-in cannot advertise a new on-disk digest after code has loaded.
try:
    ADMISSION_SOURCE_AT_LOAD = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
except OSError:
    ADMISSION_SOURCE_AT_LOAD = None

def admission_source_unchanged(digest=None):
    if ADMISSION_SOURCE_AT_LOAD is None:
        return False
    if digest is None:
        try:
            digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        except OSError:
            return False
    return hmac.compare_digest(ADMISSION_SOURCE_AT_LOAD,digest)

BACKEND_UNIX_DIRECTORY = '/run/ai-core-backend'
PERSONAL_NATIVE_MODELS = frozenset({'deepseek4b', 'qwen38', 'dasd4b'})
INFERENCE_SUPPORT_MODELS = PERSONAL_NATIVE_MODELS | {'mimo9b'}
INFERENCE_SUPPORT_SCHEMA = 'gace.ai-core.inference-support/v1'
# Owner-selected serving resource contracts. Historical PR12 is preflight
# evidence only; it is never silently selected for Contabo.
CONTABO_SHARED_PARENT_PROFILE = 'contabo-personal-8c-v1'
HISTORICAL_SHARED_PARENT_PROFILE = 'historical-pr12-6c-v1'
CONTABO_MIMO8_QUALIFICATION = 'contabo-mimo8-qualification-v1'
CONTABO_SMALL4_QUALIFICATION = 'contabo-small4-qualification-v1'
CONTABO_CPU_QUALIFICATIONS = {
    CONTABO_MIMO8_QUALIFICATION: {'mimo9b':8,'deepseek4b':3,'qwen38':3,'dasd4b':3},
    CONTABO_SMALL4_QUALIFICATION: {'mimo9b':6,'deepseek4b':4,'qwen38':4,'dasd4b':4},
}
CONTABO_PARENT_PROFILES = frozenset({CONTABO_SHARED_PARENT_PROFILE, *CONTABO_CPU_QUALIFICATIONS})
SHARED_PARENT_PROFILES = {CONTABO_SHARED_PARENT_PROFILE: (8, '0-7'),
                          HISTORICAL_SHARED_PARENT_PROFILE: (6, '0-5'),
                          **{p:(8,'0-7') for p in CONTABO_CPU_QUALIFICATIONS}}


def qualification_cpu_limit_matches(profile, model, value):
    limits = CONTABO_CPU_QUALIFICATIONS.get(profile)
    if limits is not None:
        return model in limits and value == limits[model]
    return profile != CONTABO_SHARED_PARENT_PROFILE or model != 'mimo9b' or value == 6


def qualification_thread_command_matches(cmd, limit):
    # Qualification deliberately compares one explicit -t profile. Existing
    # actual -tb absent means batch threads follow -t; reject overrides.
    if not isinstance(cmd,list) or not all(isinstance(x,str) for x in cmd):
        return False
    if any(x in ('--threads','-tb','--threads-batch') or x.startswith(('-t=','--threads=','-tb=','--threads-batch=')) for x in cmd):
        return False
    return cmd.count('-t') == 1 and cmd.index('-t')+1 < len(cmd) and cmd[cmd.index('-t')+1] == str(int(limit))


def shared_resource_policy(policy):
    profile = policy.get('shared_parent_profile')
    benchmark = policy.get('small_model_benchmark_max_requests')
    if policy.get('parent_cpu_shared') is not True:
        if 'shared_parent_profile' in policy or 'small_model_benchmark_max_requests' in policy:
            raise ValueError('INVALID_SHARED_PARENT_CPU_POLICY')
        return None, None
    if not isinstance(profile, str) or profile not in SHARED_PARENT_PROFILES:
        raise ValueError('INVALID_SHARED_PARENT_CPU_POLICY')
    if 'small_model_benchmark_max_requests' in policy and (
            profile != CONTABO_SHARED_PARENT_PROFILE or type(benchmark) is not int
            or not 1 <= benchmark <= 4 or policy.get('max_active') != benchmark):
        raise ValueError('INVALID_SHARED_PARENT_CPU_POLICY')
    if profile in CONTABO_CPU_QUALIFICATIONS and policy.get('max_active') != 2:
        raise ValueError('INVALID_CPU_QUALIFICATION_PROFILE')
    if benchmark is None and (type(policy.get('max_active')) is not int or not 1 <= policy['max_active'] <= 2):
        raise ValueError('INVALID_PERSONAL_RESOURCE_PROFILE')
    return profile, benchmark



class UnixBackendConnection(http.client.HTTPConnection):
    """Retain llama-server HTTP semantics over a local Unix socket."""
    def __init__(self, path, *, timeout=3):
        super().__init__('localhost', timeout=timeout)
        self.unix_path = path

    def connect(self):
        connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            connection.settimeout(self.timeout)
            connection.connect(self.unix_path)
        except BaseException:
            connection.close()
            raise
        self.sock = connection


def backend_http_connection(spec, *, timeout=3, upstream=False):
    """Use one backend transport for health, slots, and inference."""
    if spec.get('backend_socket'):
        return UnixBackendConnection(spec['backend_socket'], timeout=timeout)
    conn_type = UpstreamConnection if upstream else http.client.HTTPConnection
    return conn_type('127.0.0.1', spec['backend_port'], timeout=timeout)


def strict_provider_json(raw):
    """One unambiguous JSON value for native request and response evidence."""
    def unique_object(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError("duplicate JSON member")
            value[key] = item
        return value

    def reject_constant(_value):
        raise ValueError("non-JSON numeric constant")

    def finite_float(token):
        value = float(token)
        if not math.isfinite(value):
            # A syntactically valid exponent can overflow Python's float and
            # reserialize as non-JSON Infinity on the admitted native wire.
            raise ValueError("nonfinite JSON number")
        return value

    return json.loads(raw, object_pairs_hook=unique_object, parse_constant=reject_constant,
                      parse_float=finite_float)


def native_stream_http_rejection_terminal(response):
    """Recognize only the bounded explicit 4xx JSON transport rejection.

    Match the existing nonstream terminal transport rule more strictly.
    This is not physical slot idleness, an inferred cancel, or permission to
    retry a dispatched request. Any ambiguity retains the existing orphan.
    """
    if not 400 <= response.status < 500:
        return False
    lengths = response.headers.get_all("Content-Length", [])
    types = response.headers.get_all("Content-Type", [])
    if (len(lengths) != 1 or response.headers.get_all("Transfer-Encoding", [])
            or len(types) != 1 or types[0].lower().split(';', 1)[0].strip() != 'application/json'
            or not re.fullmatch(r'[0-9]{1,10}', lengths[0].strip())):
        return False
    declared = int(lengths[0])
    if not 1 <= declared <= MAX_RESPONSE_BYTES:
        return False
    try:
        raw = response.read(declared + 1)
        if len(raw) != declared:
            return False
        value = strict_provider_json(raw)
    except (OSError, TimeoutError, ValueError, UnicodeDecodeError, UpstreamHTTPException):
        return False
    # Never accept a response containing an answer/usage along with an error.
    # No provider text leaves this local scope.
    if not isinstance(value, dict) or set(value) != {'error'}:
        return False
    error = value['error']
    return isinstance(error, dict) and isinstance(error.get('message'), str) and bool(error['message'].strip())


def validate_native_generation_framing(response):
    """Apply the existing tokenizer framing contract to native generation.

    Check before publishing an SSE header, parsing a completion or
    accepting an idle slot observation. An ambiguous HTTP envelope cannot
    prove terminal generation or idle capacity; existing recovery retains
    UNKNOWN without a retry.
    """
    lengths = response.headers.get_all('Content-Length', [])
    encodings = response.headers.get_all('Transfer-Encoding', [])
    if (len(lengths) > 1 or len(encodings) > 1
            or (lengths and encodings)
            or (encodings and (encodings[0].strip().lower() != 'chunked'
                               or response.chunked is not True))
            or (lengths and not re.fullmatch(r'[0-9]{1,10}', lengths[0].strip()))):
        raise AdmissionError(502, 'UPSTREAM_HTTP_FRAMING_INVALID')


def explicit_context_command_tokens(command):
    """One positive explicit llama-server context argument, not model metadata.

    No default is inferred for an absent, ambiguous or invalid argument.
    This is an observation of the existing owner command, never resize.
    """
    if not isinstance(command, list):
        return None
    values = []
    for index, value in enumerate(command):
        if value in ('-c', '--ctx-size'):
            values.append(command[index+1] if index+1 < len(command) else None)
        elif isinstance(value, str) and value.startswith(('-c=', '--ctx-size=')):
            values.append(value.split('=', 1)[1])
    if (len(values) != 1 or not isinstance(values[0],str)
            or re.fullmatch(r'[1-9][0-9]{0,8}',values[0]) is None):
        return None
    return int(values[0])


def observed_context_owner(spec, context, logical_context):
    """Associate exact installed startup capacity, not a safe larger tier."""
    observation = spec.get('_context_owner_observation')
    if spec.get('service') not in INFERENCE_SUPPORT_MODELS:
        return None
    if not isinstance(observation,dict):
        observation = {}
    status = observation.get('source_association')
    configured = observation.get('source_context_tokens')
    runtime = observation.get('runtime_context_tokens')
    digest = observation.get('source_sha256')
    bound = (status == 'MATCH' and type(configured) is int and configured > 0
             and type(runtime) is int and runtime == configured
             and isinstance(digest,str) and re.fullmatch(r'[a-f0-9]{64}',digest) is not None)
    mismatch = status == 'MATCH' and (not bound or context != configured)
    return {
        'schema':'gace.ai-core.context-owner-capacity/v1',
        'gate_model':spec['service'],
        'source_association':'MATCH' if bound else 'UNKNOWN',
        'capacity_status':'OWNER_CONTEXT_MISMATCH' if mismatch else
                          'SOURCE_COMMAND_PROVIDER_MATCH' if bound else
                          'OBSERVED_PROVIDER_CONTEXT_OWNER_UNBOUND',
        'loaded_source_context_tokens':configured if type(configured) is int and configured > 0 else None,
        'runtime_command_context_tokens':runtime if type(runtime) is int and runtime > 0 else None,
        'provider_allocated_context_tokens':context,
        'logical_context_tokens':logical_context,
        'source_bound_context_tokens':logical_context if bound and not mismatch else None,
        'loaded_source_sha256':digest if bound else None,
        'provider_total_slots':1,
        'trained_context_status':'NOT_MEASURED_BY_PREFLIGHT',
        'resize_authorized':False,
        'larger_capacity_qualified':False,
    }


def context_owner_capacity_headers(diagnostic):
    """Separate optional read-only metadata; do not change support schema."""
    receipt = diagnostic.get('context_owner_capacity') if isinstance(diagnostic,dict) else None
    if not isinstance(receipt,dict):
        return ()
    payload = dict(receipt)
    for key in ('input_tokens','requested_max_tokens','effective_max_tokens','margin_tokens',
                'output_tokens_available','max_input_tokens_for_full_request',
                'full_request_fits','input_reduction_required_tokens'):
        if key in diagnostic:
            payload[key] = diagnostic[key]
    wire = json.dumps(payload,separators=(',',':'),ensure_ascii=True)
    return (('X-AI-Core-Context-Owner-Capacity',wire),) if len(wire) <= 1536 else ()


def local_chat_token_budget(spec, payload, *, practice=False, diagnostic=None):
    """Measure the actual local chat template and tokenizer under the existing lease.

    Reuse the same private backend lease and actual template for normal local
    development. Practice retains its adopted 8192-token ceiling. No global
    generation cap, model resource or external authority change.
    """
    scope = "STUDENT_PRACTICE" if practice else "LOCAL_CHAT"
    requested = payload.get("max_tokens")
    if type(requested) is not int or requested < 1:
        raise AdmissionError(422, scope + "_TOKEN_BUDGET_INVALID")
    def mark(**values):
        if isinstance(diagnostic, dict):
            diagnostic.update(values)

    counted_chat_wire = None
    def read(method, path, body=None, *, optional=False):
        nonlocal counted_chat_wire
        mark(stage="token_preflight", operation=path, upstream_status=None, failure_kind=None)
        conn = backend_http_connection(spec, timeout=15)
        try:
            wire_body = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
            # Bind the exact prepared chat body actually counted. On older
            # providers, apply-template receives that same chat body; the
            # subsequent tokenizer request is only its rendered text.
            if path in ("/v1/chat/completions/input_tokens", "/apply-template") and wire_body is not None:
                counted_chat_wire = wire_body
            conn.request(method, path, body=wire_body,
                         headers={"Content-Type": "application/json"})
            response = conn.getresponse()
            mark(upstream_status=response.status)
            # A bounded HTTPResponse.read(amt) can return EOF early even
            # with valid JSON. Never treat a partial/ambiguous upstream
            # envelope as the native tokenizer or context measurement.
            lengths = response.headers.get_all("Content-Length", [])
            encodings = response.headers.get_all("Transfer-Encoding", [])
            declared_length = None
            if (len(lengths) > 1 or len(encodings) > 1
                    or (lengths and encodings)
                    or (encodings and (encodings[0].strip().lower() != "chunked"
                                       or response.chunked is not True))):
                mark(failure_kind="invalid_response_framing")
                raise AdmissionError(503, scope + "_TOKEN_BUDGET_INVALID")
            if lengths:
                if not re.fullmatch(r"[0-9]{1,10}", lengths[0].strip()):
                    mark(failure_kind="invalid_response_framing")
                    raise AdmissionError(503, scope + "_TOKEN_BUDGET_INVALID")
                declared_length = int(lengths[0])
                if declared_length > MAX_RESPONSE_BYTES:
                    mark(failure_kind="response_too_large")
                    raise AdmissionError(503, scope + "_TOKEN_BUDGET_UNAVAILABLE")
            raw = response.read(MAX_RESPONSE_BYTES + 1)
            if declared_length is not None and len(raw) != declared_length:
                mark(failure_kind="invalid_response_framing")
                raise AdmissionError(503, scope + "_TOKEN_BUDGET_INVALID")
            if len(raw) > MAX_RESPONSE_BYTES:
                mark(failure_kind="response_too_large")
                raise AdmissionError(503, scope + "_TOKEN_BUDGET_UNAVAILABLE")
            if optional and response.status in (404, 405):
                mark(fallback="apply-template-tokenize", upstream_status=response.status)
                return None
            if response.status != 200 or len(raw) > MAX_RESPONSE_BYTES:
                mark(failure_kind="backend_http" if response.status != 200 else "response_too_large")
                raise AdmissionError(503, scope + "_TOKEN_BUDGET_UNAVAILABLE")
            # Capacity receipts must come from one unambiguous successful
            # provider object, not a mixed error/count or last duplicate key.
            # Reject non-JSON constants rather than silently accepting them.
            # Older provider 404/405 fallback was handled above; an explicit
            # error:null on a successful response stays backward compatible.
            try:
                value = strict_provider_json(raw)
            except (ValueError, UnicodeDecodeError) as exc:
                mark(failure_kind="invalid_response", exception_type=type(exc).__name__)
                raise AdmissionError(503, scope + "_TOKEN_BUDGET_INVALID") from exc
            if not isinstance(value, dict) or value.get("error") is not None:
                mark(failure_kind="invalid_response")
                raise AdmissionError(503, scope + "_TOKEN_BUDGET_INVALID")
            return value
        except (OSError, ValueError, TypeError, UpstreamHTTPException) as exc:
            mark(failure_kind="backend_unavailable", exception_type=type(exc).__name__)
            raise AdmissionError(503, scope + "_TOKEN_BUDGET_UNAVAILABLE") from exc
        finally:
            conn.close()

    props = read("GET", "/props")
    settings = props.get("default_generation_settings")
    context = settings.get("n_ctx") if isinstance(settings, dict) else None
    if (type(context) is not int or context < 1
            or type(props.get("total_slots")) is not int or props["total_slots"] != 1):
        mark(failure_kind="context_unverified")
        raise AdmissionError(503, scope + "_CONTEXT_UNVERIFIED")
    # Preserve the adopted 8192-token context limit even if the live backend
    # reports a larger context. Allow a small margin for BOS/template variation.
    physical_context = context
    if practice:
        context = min(context, 8192)
    owner_context = observed_context_owner(spec, physical_context, context)
    if owner_context is not None:
        mark(context_owner_capacity=owner_context)
        if owner_context['capacity_status']=='OWNER_CONTEXT_MISMATCH':
            mark(failure_kind='owner_context_mismatch')
            raise AdmissionError(503,scope+"_CONTEXT_OWNER_MISMATCH")
    # Native llama.cpp counts the same chat-completion request, including its
    # template/tool/schema options. Only older builds lacking this endpoint
    # use the previously qualified apply-template + tokenize fallback.
    # https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
    native = read("POST", "/v1/chat/completions/input_tokens", payload, optional=True)
    if native is not None:
        input_tokens = native.get("input_tokens")
        if type(input_tokens) is not int or input_tokens < 1:
            mark(failure_kind="invalid_response")
            raise AdmissionError(503, scope + "_TOKEN_COUNT_INVALID")
        mark(input_count_method="NATIVE_CHAT_INPUT_TOKENS")
    else:
        rendered = read("POST", "/apply-template", payload).get("prompt")
        if not isinstance(rendered, str) or not rendered.strip():
            mark(failure_kind="invalid_response")
            raise AdmissionError(503, scope + "_TEMPLATE_INVALID")
        tokens = read("POST", "/tokenize", {"content": rendered, "add_special": True,
                                           "parse_special": True}).get("tokens")
        if not isinstance(tokens, list) or not tokens or any(type(t) is not int or t < 0 for t in tokens):
            raise AdmissionError(503, scope + "_TOKEN_COUNT_INVALID")
        input_tokens = len(tokens)
        mark(input_count_method="APPLY_TEMPLATE_TOKENIZE")
    capacity = measured_context_capacity(context_tokens=context,
        input_tokens=input_tokens, requested_max_tokens=requested,
        margin_tokens=32, min_output_tokens=256)
    if diagnostic is not None:
        diagnostic.update(capacity)
        # No hashing on the normal successful path. Keep only the digest of
        # the actual counted chat request when the complete output will not fit.
        if not capacity["full_request_fits"] and counted_chat_wire is not None:
            diagnostic['prepared_request_sha256'] = hashlib.sha256(counted_chat_wire).hexdigest()
    if capacity["effective_max_tokens"] == 0:
        mark(failure_kind="context_budget")
        raise AdmissionError(422, scope + "_CONTEXT_INSUFFICIENT")
    return context, capacity["effective_max_tokens"]



def student_practice_token_budget(spec, payload):
    return local_chat_token_budget(spec, payload, practice=True)

def confirmed_client_transport_lost(connection):
    """Nonblocking hard-error proof only. FIN/RDHUP/peek EOF is not cancel.

    HTTP clients may half-close their write side while waiting for a response.
    Only a local invalid descriptor or explicit fatal socket error is treated
    as confirmed transport loss; absence/unknown is not evidence of cancellation.
    """
    fatal = {errno.ECONNRESET, errno.ECONNABORTED, errno.EPIPE, errno.ENOTCONN, errno.EBADF}
    try:
        fd = connection.fileno()
        if fd < 0:
            return True
        poller = select.poll()
        poller.register(fd, select.POLLERR | select.POLLNVAL)
        for _, flags in poller.poll(0):
            if flags & select.POLLNVAL:
                return True
            if flags & select.POLLERR and connection.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR) in fatal:
                return True
        return False
    except OSError as error:
        return error.errno in fatal
    except (AttributeError, TypeError, ValueError):
        return False


class AdmissionError(Exception):
    def __init__(self, status, code):
        self.status, self.code = status, code
        super().__init__(code)


def validate_resident_only_qualification_policy(model,item):
    """A private owner-approved exact case, never enabled by request alone."""
    if 'resident_only_qualification' not in item:
        return
    value=item['resident_only_qualification']
    if (model not in INFERENCE_SUPPORT_MODELS or item.get('native_direct_api') is not True
            or type(value) is not dict or set(value)!={'request_sha256','stream'}
            or not isinstance(value['request_sha256'],str)
            or re.fullmatch(r'[a-f0-9]{64}',value['request_sha256']) is None
            or type(value['stream']) is not bool):
        raise ValueError('INVALID_RESIDENT_ONLY_QUALIFICATION_POLICY:'+model)

def load_policy(path):
    policy = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if not isinstance(policy, dict) or policy.get('schema') != 'ai-core/model-policy/v1':
        raise ValueError('INVALID_POLICY_SCHEMA')
    models = policy.get('models')
    if not isinstance(models, dict) or not models:
        raise ValueError('NO_POLICY_MODELS')
    for model, item in models.items():
        if not isinstance(model, str) or not re.fullmatch(r'[a-z][a-z0-9_-]{0,40}', model):
            raise ValueError('INVALID_SERVICE_NAME')
        if not isinstance(item, dict) or not isinstance(item.get('warm'), bool):
            raise ValueError('INVALID_MODEL_POLICY:' + model)
        if ('native_direct_api' in item and (type(item['native_direct_api']) is not bool
                or (item['native_direct_api'] and model not in INFERENCE_SUPPORT_MODELS))):
            raise ValueError('INVALID_NATIVE_DIRECT_POLICY:' + model)
        validate_resident_only_qualification_policy(model,item)
        if 'native_inference_defaults' in item:
            if item.get('native_direct_api') is not True:
                raise ValueError('INVALID_NATIVE_INFERENCE_DEFAULTS:' + model)
            try:
                if __package__:
                    from .personal_inference_profile import validate_native_inference_defaults
                else:
                    from personal_inference_profile import validate_native_inference_defaults
                validate_native_inference_defaults(model,item['native_inference_defaults'])
            except (ValueError,TypeError,OverflowError) as exc:
                raise ValueError('INVALID_NATIVE_INFERENCE_DEFAULTS:' + model) from exc
        port = item.get('gate_port')
        if type(port) is not int or not (1024 <= port <= 65535):
            raise ValueError('INVALID_GATE_PORT:' + model)
    ports = [item['gate_port'] for item in models.values()]
    if len(set(ports)) != len(ports):
        raise ValueError('DUPLICATE_GATE_PORT')
    max_loaded, max_active = policy.get('max_resident'), policy.get('max_active')
    if not (type(max_loaded) is int and type(max_active) is int
            and 1 <= max_active <= max_loaded <= len(models)):
        raise ValueError('INVALID_ADMISSION_LIMITS')
    idle = policy.get('idle_seconds')
    if type(idle) is not int or not (10 <= idle <= 3600):
        raise ValueError('INVALID_IDLE_SECONDS')
    if type(policy.get("restore_warm",False)) is not bool:
        raise ValueError("INVALID_WARM_RESTORE_POLICY")
    if policy.get("restore_warm") and sum(x["warm"] for x in models.values())>max_loaded:
        raise ValueError("WARM_RESIDENCY_EXCEEDS_POLICY")
    personal_resource_profile = policy.get('personal_model_resource_profile', False)
    if type(personal_resource_profile) is not bool:
        raise ValueError('INVALID_PERSONAL_RESOURCE_PROFILE')
    shared_profile, benchmark = shared_resource_policy(policy)
    if personal_resource_profile:
        if __package__:
            from .personal_inference_profile import PERSONAL_IDENTITIES
        else:
            from personal_inference_profile import PERSONAL_IDENTITIES
        if (max_active > 2 and benchmark is None) or any(model not in PERSONAL_IDENTITIES or
                models[model]['gate_port'] != PERSONAL_IDENTITIES[model][1] for model in models):
            raise ValueError('INVALID_PERSONAL_RESOURCE_PROFILE')
    shared = policy.get('parent_cpu_shared', False)
    if type(shared) is not bool or (shared and (
            not personal_resource_profile or not valid_shared_personal_models(models)
            or max_loaded != 4)):
        raise ValueError('INVALID_SHARED_PARENT_CPU_POLICY')
    # The existing shared-profile error remains authoritative for its
    # own exact profile. Non-shared personal policies cannot warm DASD either.
    if personal_resource_profile and 'dasd4b' in models and models['dasd4b']['warm'] is not False:
        raise ValueError('DASD_ON_DEMAND_WARM_FORBIDDEN')
    return policy


def valid_shared_personal_models(models):
    """Exact four registered identities and existing warm/on-demand roles.

    Legacy bridges never participate; distinct-model limits and MiMo
    exclusivity are separately enforced by the selected admission contract.
    """
    return (set(models) == {'deepseek4b', 'qwen38', 'mimo9b', 'dasd4b'}
            and {m for m, item in models.items() if item.get('warm')} ==
                {'deepseek4b', 'qwen38', 'mimo9b'}
            and all(type(item.get('warm')) is bool for item in models.values())
            and all(item.get('exclusive_inference', False) is False for item in models.values()))


def parse_bytes(value):
    match = re.fullmatch(r'([1-9][0-9]*)([kmg])', str(value).lower())
    if not match:
        raise ValueError('INVALID_MEMORY_LIMIT')
    return int(match.group(1)) * {'k':1024, 'm':1024**2, 'g':1024**3}[match.group(2)]


def model_specs_from_compose(path, policy):
    """Derive model IDs, limits and backend ports from existing Compose source."""
    compose_path = Path(path).resolve()
    compose_bytes = compose_path.read_bytes()
    cfg = yaml.safe_load(compose_bytes.decode('utf-8'))
    compose_sha256 = hashlib.sha256(compose_bytes).hexdigest()
    services = cfg.get('services') or {}
    specs = {}
    shared_profile, _ = shared_resource_policy(policy)
    for model, item in policy['models'].items():
        svc = services.get(model)
        if not isinstance(svc, dict):
            raise ValueError('MISSING_COMPOSE_SERVICE:' + model)
        cmd = svc.get('command') or []
        if not isinstance(cmd, list) or '-m' not in cmd:
            raise ValueError('MISSING_MODEL_ID:' + model)
        idx = cmd.index('-m')
        if idx + 1 >= len(cmd) or not str(cmd[idx + 1]).startswith('/models/'):
            raise ValueError('INVALID_MODEL_ID:' + model)
        ports = svc.get('ports') or []
        listen = None
        if '--host' in cmd and cmd.index('--host') + 1 < len(cmd):
            listen = cmd[cmd.index('--host') + 1]
        expected_socket = BACKEND_UNIX_DIRECTORY + '/' + model + '.sock'
        unix = listen == expected_socket
        if isinstance(listen, str) and listen.endswith('.sock') and not unix:
            raise ValueError('INVALID_BACKEND_UNIX_PATH:' + model)
        if unix:
            if ports:
                raise ValueError('BACKEND_UNIX_TCP_PUBLISHED:' + model)
            mounts = svc.get('volumes') or []
            if 'ai-core-backend-bus:' + BACKEND_UNIX_DIRECTORY not in mounts:
                raise ValueError('BACKEND_UNIX_VOLUME_MISSING:' + model)
        else:
            if len(ports) != 1:
                raise ValueError('INVALID_BACKEND_PORT:' + model)
            parts = str(ports[0]).split(':')
            if len(parts) != 3 or parts[0] != '127.0.0.1' or not parts[1].isdigit():
                raise ValueError('BACKEND_NOT_LOOPBACK:' + model)
        memory = str(svc.get('mem_limit') or '')
        limit_bytes = parse_bytes(memory)
        try:
            cpus = float(svc.get('cpus') or 0)
        except (TypeError, ValueError):
            raise ValueError('INVALID_CPU_LIMIT:' + model)
        if not (0 < cpus <= 64):
            raise ValueError('INVALID_CPU_LIMIT:' + model)
        if '--cache-ram' not in cmd:
            raise ValueError('PROMPT_CACHE_CONTRACT_MISSING:' + model)
        specs[model] = {'model_id':cmd[idx+1], 'gate_port':item['gate_port'],
                        'service':model, 'memory_limit_bytes':limit_bytes,
                        'cpu_limit':cpus, 'warm':item['warm']}
        if model in INFERENCE_SUPPORT_MODELS:
            # Loaded source is only a candidate association: an embedded
            # transition may legitimately differ from canonical actual Docker
            # owner source. Do not promote it merely because Gate loaded it.
            specs[model]['_context_source_path'] = str(compose_path)
            specs[model]['_context_source_sha256'] = compose_sha256
            specs[model]['_source_context_tokens'] = explicit_context_command_tokens(cmd)
        if policy.get('parent_cpu_shared') is True:
            # Explicit shared-parent profile: child CPU ceilings are not
            # exclusive allocations. Keep all source/runtime identities and
            # the private UDS boundary. Never activate from a request.
            if (svc.get('cgroup_parent') != 'ai-core.slice' or svc.get('cpuset') != SHARED_PARENT_PROFILES[shared_profile][1]
                    or not unix):
                raise ValueError('SHARED_CPU_BACKEND_NOT_PARENT_BOUND:' + model)
            if parse_bytes(str(svc.get('memswap_limit') or '')) != limit_bytes:
                raise ValueError('SHARED_CPU_SWAP_LIMIT_MISMATCH:' + model)
            cores, _ = SHARED_PARENT_PROFILES[shared_profile]
            if cpus > cores or not qualification_cpu_limit_matches(shared_profile, model, cpus):
                raise ValueError('SHARED_CPU_LIMIT_MISMATCH:' + model)
            specs[model]['parent_cpu_shared'] = True
            specs[model]['shared_parent_profile'] = shared_profile
            if shared_profile in CONTABO_CPU_QUALIFICATIONS:
                if not qualification_thread_command_matches(cmd,cpus):
                    raise ValueError('CPU_QUALIFICATION_THREAD_COMMAND_MISMATCH:' + model)
                specs[model]['_cpu_qualification_command'] = tuple(cmd)
        if item.get('native_direct_api') is True:
            # Default off; only a registered owner policy can activate this
            # source candidate. The client label is not a security principal.
            if model not in INFERENCE_SUPPORT_MODELS:
                raise ValueError('INVALID_NATIVE_DIRECT_POLICY:' + model)
            specs[model]['native_direct_api'] = True
            validate_resident_only_qualification_policy(model,item)
            if 'resident_only_qualification' in item:
                specs[model]['resident_only_qualification'] = dict(item['resident_only_qualification'])
            if 'native_inference_defaults' in item:
                specs[model]['native_inference_defaults'] = dict(item['native_inference_defaults'])
        if unix:
            specs[model]['backend_socket'] = expected_socket
        else:
            specs[model]['backend_port'] = int(parts[1])
    if policy.get('personal_model_resource_profile') is True:
        if __package__:
            from .personal_inference_profile import validate_personal_model_spec
        else:
            from personal_inference_profile import validate_personal_model_spec
        for model, spec in specs.items():
            validate_personal_model_spec(model, spec)
    if len({bool(v.get('backend_socket')) for v in specs.values()}) > 1:
        raise ValueError('MIXED_BACKEND_TRANSPORT')
    tcp_ports = [v['backend_port'] for v in specs.values()
                 if 'backend_port' in v]
    if len(set(tcp_ports)) != len(tcp_ports):
        raise ValueError('DUPLICATE_BACKEND_PORT')
    return specs


def parent_cgroup_folder(*, cgroup_root=Path('/sys/fs/cgroup'),
                         control_group=None):
    """Resolve the same read-only Host parent in normal and handoff admission."""
    if control_group is None:
        control_group = os.environ.get('AI_CORE_PARENT_CONTROL_GROUP') or None
    if control_group is None:
        r = subprocess.run(['systemctl', 'show', 'ai-core.slice',
                            '-p', 'ControlGroup', '--value'],
                           capture_output=True, text=True, timeout=8, check=False)
        if r.returncode or not r.stdout.strip():
            raise AdmissionError(503, 'PARENT_SLICE_MISSING')
        control_group = r.stdout.strip()
    if (not isinstance(control_group, str) or
            not control_group.startswith('/') or
            '..' in Path(control_group).parts):
        raise AdmissionError(503, 'INVALID_CONTROL_GROUP')
    return cgroup_root / control_group.lstrip('/')


def verify_parent_budget(specs, policy, *, cgroup_root=Path('/sys/fs/cgroup'),
                         control_group=None):
    """Read current parent cgroup ceilings; never overwrite approved limits."""
    folder = parent_cgroup_folder(cgroup_root=cgroup_root,
                                  control_group=control_group)
    try:
        mem_max = int((folder/'memory.max').read_text().strip())
        mem_high = int((folder/'memory.high').read_text().strip())
        quota, period = (folder/'cpu.max').read_text().strip().split()
        cpu_cores = int(quota)/int(period)
    except (OSError, ValueError, ZeroDivisionError) as error:
        raise AdmissionError(503, 'PARENT_BUDGET_UNAVAILABLE') from error
    if not (mem_max > 0 and 0 < mem_high <= mem_max and cpu_cores > 0):
        raise AdmissionError(503, 'PARENT_BUDGET_INVALID')
    count = policy['max_resident']
    maximum_memory = sum(sorted((x['memory_limit_bytes'] for x in specs.values()),
                                reverse=True)[:count])
    maximum_cpu = sum(sorted((x['cpu_limit'] for x in specs.values()),
                             reverse=True)[:count])
    if policy.get('parent_cpu_shared') is True:
        # Child ceilings are not dedicated allocations. The approved
        # kernel parent is authoritative; never switch profiles from live values.
        try:
            shared_profile, _ = shared_resource_policy(policy)
        except ValueError as error:
            raise AdmissionError(409, 'SHARED_PARENT_BUDGET_INVALID') from error
        parent_cores, parent_cpuset = SHARED_PARENT_PROFILES[shared_profile]
        contabo = shared_profile in CONTABO_PARENT_PROFILES
        if contabo:
            try:
                effective_cpuset = (folder/'cpuset.cpus.effective').read_text().strip()
            except OSError as error:
                raise AdmissionError(503, 'PARENT_BUDGET_UNAVAILABLE') from error
            if (effective_cpuset != parent_cpuset or mem_high != 34 * 1024**3
                    or mem_max != 36 * 1024**3
                    or 'mimo9b' not in specs
                    or any(not qualification_cpu_limit_matches(shared_profile,m,s.get('cpu_limit')) for m,s in specs.items())):
                raise AdmissionError(409, 'SHARED_PARENT_BUDGET_INVALID')
        if (policy.get('personal_model_resource_profile') is not True
                or not valid_shared_personal_models(specs)
                or count != 4 or type(policy.get('max_active')) is not int
                or not all(s.get('parent_cpu_shared') is True
                           and s.get('shared_parent_profile') == shared_profile for s in specs.values())
                or int(period) <= 0 or int(quota) != parent_cores * int(period)
                or mem_high > 34 * 1024**3 or mem_max > 36 * 1024**3
                or maximum_memory > mem_high
                or any(s['cpu_limit'] > cpu_cores for s in specs.values())):
            raise AdmissionError(409, 'SHARED_PARENT_BUDGET_INVALID')
        # Only the owner policy and real parent/child readbacks qualify this
        # arithmetic.  Do not change cgroups or claim 4 simultaneous requests.
        maximum_cpu = min(maximum_cpu, cpu_cores)
    elif any(s.get('parent_cpu_shared') for s in specs.values()):
        raise AdmissionError(409, 'SHARED_PARENT_BUDGET_INVALID')
    if maximum_memory > mem_max or maximum_cpu > cpu_cores + 0.01:
        raise AdmissionError(409, 'CONFIGURED_RESIDENTS_EXCEED_PARENT_BUDGET')
    return {'parent_memory_max':mem_max, 'parent_memory_high':mem_high,
            'parent_cpu_cores':cpu_cores, 'selected_memory_ceiling':maximum_memory,
            'selected_cpu_ceiling':maximum_cpu}



def read_adapter_route(folder,model):
    if model not in ("qwen35","coder"):return None
    if __package__:
        from .training_control import read_intent
    else:
        from training_control import read_intent
    value=read_intent(Path(folder)/("runtime-adapter-"+model+".json"))
    if value is None:return None
    if value.get("schema")!="gace.ai-core.runtime-route/v1" or value.get("model")!=model:
        raise AdmissionError(503,"ADAPTER_ROUTE_INVALID")
    if value.get("state")=="SWITCHING":
        raise AdmissionError(503,"ADAPTER_SWITCH_RECOVERY_REQUIRED")
    fields={"schema","state","model","binding_digest","conversion_digest","peft_artifact_sha256",
            "gguf_sha256","base_gguf_sha256","source_path","backend_path","promotion_receipt_digest",
            "authorization_digest","rollback_digest","runtime_id"}
    if set(value)!=fields or value["state"]!="PROMOTED" or any(
            not isinstance(value[k],str) or not re.fullmatch(r"[a-f0-9]{64}",value[k])
            for k in fields-{"schema","state","model","source_path","backend_path"}):
        raise AdmissionError(503,"ADAPTER_ROUTE_INVALID")
    path=Path(value["source_path"])
    expected_root=Path("/home/admin1/projects/ai-core/.ai-core/runs")
    if (path.parent.parent!=expected_root or path.name!="runtime-"+value["binding_digest"]+".gguf"
            or not re.fullmatch(model+r"-formal-[A-Za-z0-9][A-Za-z0-9._-]{0,100}",path.parent.name)
            or value["backend_path"]!="/runtime-adapter-"+value["binding_digest"]+".gguf"):
        raise AdmissionError(503,"ADAPTER_ROUTE_PATH_INVALID")
    # A private route pointer alone is not a promotion proof. Re-read the
    # separately issued durable stage chain and actual activation evidence.
    if __package__:
        from .adapter_receipts import StageReceipt,file_hash,ReceiptError
    else:
        from adapter_receipts import StageReceipt,file_hash,ReceiptError
    def proof(prefix,h):
        path=Path(folder)/(prefix+h+".json")
        if file_hash(path)!=h:raise ValueError("proof hash")
        return read_intent(path)
    try:
        h=value["promotion_receipt_digest"]
        promoted=StageReceipt(**proof("runtime-stage-",h))
        active=StageReceipt(**proof("runtime-stage-",promoted.previous_digest))
        loaded=StageReceipt(**proof("runtime-stage-",active.previous_digest))
        for receipt,stage,owner in ((loaded,"LOADED","model-loader"),(active,"ACTIVE","runtime-owner"),
                                    (promoted,"PROMOTED","promotion-owner")):
            if (receipt.stage,receipt.owner,receipt.result,receipt.binding_digest,
                receipt.runtime_id,receipt.runtime_artifact_sha256)!=(stage,owner,"PASS",value["binding_digest"],
                    value["runtime_id"],value["peft_artifact_sha256"]):
                raise ValueError("receipt binding")
        if (promoted.authorization_digest,promoted.rollback_digest)!=(value["authorization_digest"],value["rollback_digest"]):
            raise ValueError("promotion binding")
        load=proof("runtime-activation-",loaded.evidence_digest)
        act=proof("runtime-active-",active.evidence_digest)
        rollback=proof("runtime-rollback-",value["rollback_digest"])
        if (load["binding_digest"]!=value["binding_digest"] or load["conversion_digest"]!=value["conversion_digest"]
                or load["authorization_digest"]!=value["authorization_digest"]
                or load["snapshot"]["runtime_id"]!=value["runtime_id"]
                or load["snapshot"]["adapter_sha256"]!=value["gguf_sha256"]
                or load["snapshot"]["base_gguf_sha256"]!=value["base_gguf_sha256"]
                or act["loaded_receipt_digest"]!=loaded.receipt_digest or act["snapshot"]!=load["snapshot"]
                or rollback["binding_digest"]!=value["binding_digest"]
                or rollback["previous"]["smoke_sha256"]!=rollback["restored"]["smoke_sha256"]):
            raise ValueError("runtime evidence binding")
    except (OSError,ValueError,TypeError,KeyError,ReceiptError) as exc:
        raise AdmissionError(503,"ADAPTER_PROMOTION_EVIDENCE_INVALID") from exc
    return value


class ExistingContainerDriver:
    """Operate only already provisioned, Compose-owned, admitted containers.

    A Compose 'up' could recreate a backend WITHOUT the separately installed
    cgroup_parent override; Docker start/stop preserves existing HostConfig.
    """
    def __init__(self, compose_file, timeout=45):
        self.compose_file = str(Path(compose_file).resolve())
        self.timeout = timeout
        self.adapter_boots={}
        self.adapter_folder=None
        self.lane_inspect_identities = {}
        self.context_owner_admissions = threading.local()

    def _run(self, *args):
        result = subprocess.run(['docker', *args], capture_output=True, text=True,
                                timeout=self.timeout, check=False)
        if result.returncode:
            raise AdmissionError(503, 'EXISTING_CONTAINER_COMMAND_FAILED')
        return result.stdout.strip()

    def assert_retired_backends_stopped(self, specs):
        """The two-model production policy must not hide legacy residents."""
        if specs and all(s.get('parent_cpu_shared') is True for s in specs.values()):
            # PR12 serving-only transition: no unaccounted legacy model or
            # existing training owner may remain running beside the personal set.
            running=set(self._run("ps","--format","{{.Names}}").splitlines())
            if "cursor-lord-mimo9b-dev" in running:
                raise AdmissionError(409,"EXTERNAL_MIMO_OWNER_STILL_RUNNING")
            if "ai-core-training-owner" in running:
                raise AdmissionError(409,"TRAINING_OWNER_STILL_RUNNING")
            if running & {"ai-granite","ai-qwen3","ai-ministral","ai-coder","ai-qwen35"}:
                raise AdmissionError(409,"RETIRED_BACKEND_STILL_RUNNING")
            return
        if set(specs) != {"coder","qwen35"}:
            return
        running=set(self._run("ps","--filter","label=com.docker.compose.project=ai-core",
                              "--format","{{.Names}}").splitlines())
        if running & {"ai-granite","ai-qwen3","ai-ministral"}:
            raise AdmissionError(409,"RETIRED_BACKEND_STILL_RUNNING")

    def _inspect(self, spec, *, context_owner_out=None):
        try:
            records = json.loads(self._run('inspect', 'ai-'+spec['service']))
        except (ValueError, TypeError) as error:
            raise AdmissionError(503, 'INVALID_DOCKER_INSPECT') from error
        if not isinstance(records, list) or len(records) != 1:
            raise AdmissionError(503, 'EXISTING_CONTAINER_MISSING')
        container = records[0]
        if container.get('Name') != '/ai-'+spec['service']:
            raise AdmissionError(409, 'CONTAINER_IDENTITY_MISMATCH')
        hc = container.get('HostConfig') or {}
        labels = (container.get('Config') or {}).get('Labels') or {}
        if labels.get('com.docker.compose.project') != 'ai-core' or labels.get('com.docker.compose.service') != spec['service']:
            raise AdmissionError(409, 'COMPOSE_OWNER_MISMATCH')
        if (hc.get('RestartPolicy') or {}).get('Name') != 'no':
            raise AdmissionError(409, 'BACKEND_RESTART_POLICY_NOT_MANAGED')
        if hc.get('CgroupParent') != 'ai-core.slice':
            raise AdmissionError(409, 'BACKEND_CGROUP_NOT_PROTECTED')
        if int(hc.get('Memory') or 0) != spec['memory_limit_bytes']:
            raise AdmissionError(409, 'BACKEND_MEMORY_LIMIT_MISMATCH')
        if int(hc.get('NanoCpus') or 0) != round(spec['cpu_limit']*1_000_000_000):
            raise AdmissionError(409, 'BACKEND_CPU_LIMIT_MISMATCH')
        if spec.get('parent_cpu_shared') is True:
            profile = spec.get('shared_parent_profile')
            if profile not in SHARED_PARENT_PROFILES or hc.get('CpusetCpus') != SHARED_PARENT_PROFILES[profile][1]:
                raise AdmissionError(409, 'BACKEND_CPUSET_MISMATCH')
            if type(hc.get('MemorySwap')) is not int or hc['MemorySwap'] != spec['memory_limit_bytes']:
                raise AdmissionError(409, 'BACKEND_MEMORY_SWAP_LIMIT_MISMATCH')
        ports = (hc.get('PortBindings') or {}).get('8080/tcp') or []
        if spec.get('backend_socket'):
            if any(value for value in (hc.get('PortBindings') or {}).values()):
                raise AdmissionError(409, 'BACKEND_UNIX_TCP_EXPOSED')
            mounts = container.get('Mounts') or []
            if not any(isinstance(mount, dict) and
                       mount.get('Type') == 'volume' and
                       mount.get('Name') == 'ai-core-backend-bus' and
                       mount.get('Destination') == BACKEND_UNIX_DIRECTORY
                       for mount in mounts):
                raise AdmissionError(409, 'BACKEND_UNIX_VOLUME_NOT_SHARED')
        elif (len(ports) != 1 or ports[0].get('HostIp') != '127.0.0.1'
                or str(ports[0].get('HostPort')) != str(spec['backend_port'])):
            raise AdmissionError(409, 'BACKEND_LOOPBACK_PORT_MISMATCH')
        cmd = (container.get('Config') or {}).get('Cmd') or []
        if spec.get('shared_parent_profile') in CONTABO_CPU_QUALIFICATIONS:
            # Existing owner must prove the full immutable source command,
            # not just quota or a stale embedded transition. Never downgrade
            # CPU qualification to unassociated legacy readiness.
            source_path=spec.get('_context_source_path')
            source_sha=spec.get('_context_source_sha256')
            if (source_path != self.compose_file or labels.get('com.docker.compose.project.config_files') != source_path
                    or tuple(cmd) != spec.get('_cpu_qualification_command')
                    or not qualification_thread_command_matches(cmd,spec['cpu_limit'])):
                raise AdmissionError(409,'CPU_QUALIFICATION_OWNER_COMMAND_MISMATCH')
            try:
                current=hashlib.sha256(Path(source_path).read_bytes()).hexdigest()
            except (OSError,TypeError) as error:
                raise AdmissionError(503,'CPU_QUALIFICATION_OWNER_SOURCE_UNAVAILABLE') from error
            if not isinstance(source_sha,str) or not hmac.compare_digest(current,source_sha):
                raise AdmissionError(409,'CPU_QUALIFICATION_OWNER_SOURCE_CHANGED')
            env=(container.get('Config') or {}).get('Env') or []
            if not isinstance(env,list) or any(not isinstance(v,str) or v.split('=',1)[0] in ('LLAMA_ARG_THREADS','LLAMA_ARG_THREADS_BATCH') for v in env):
                raise AdmissionError(409,'CPU_QUALIFICATION_THREAD_ENV_UNVERIFIED')
        if '-m' not in cmd or cmd.index('-m')+1 >= len(cmd) or cmd[cmd.index('-m')+1] != spec['model_id']:
            raise AdmissionError(409, 'BACKEND_MODEL_ID_MISMATCH')
        if spec.get('backend_socket'):
            if ('--host' not in cmd or cmd.index('--host')+1 >= len(cmd) or
                    cmd[cmd.index('--host')+1] != spec['backend_socket']):
                raise AdmissionError(409, 'BACKEND_UNIX_LISTENER_MISMATCH')
        if spec['service'] in INFERENCE_SUPPORT_MODELS:
            configured = spec.get('_source_context_tokens')
            source_path = spec.get('_context_source_path')
            source_digest = spec.get('_context_source_sha256')
            runtime_context = explicit_context_command_tokens(cmd)
            exact_label = (isinstance(source_path,str) and source_path == self.compose_file
                           and labels.get('com.docker.compose.project.config_files') == source_path)
            associated = False
            if exact_label and type(configured) is int and configured > 0:
                try:
                    current_digest = hashlib.sha256(Path(source_path).read_bytes()).hexdigest()
                except OSError as error:
                    raise AdmissionError(503,'BACKEND_CONTEXT_OWNER_SOURCE_UNAVAILABLE') from error
                if (not isinstance(source_digest,str) or not hmac.compare_digest(source_digest,current_digest)):
                    raise AdmissionError(409,'BACKEND_CONTEXT_OWNER_SOURCE_CHANGED')
                if runtime_context != configured:
                    raise AdmissionError(409,'BACKEND_CONTEXT_OWNER_COMMAND_MISMATCH')
                associated = True
            if context_owner_out is not None:
                context_owner_out.update({
                    'source_association':'MATCH' if associated else 'UNKNOWN',
                    'source_context_tokens':configured,
                    'runtime_context_tokens':runtime_context,
                    'source_sha256':source_digest if associated else None})
        # Existing verified Docker inspect is already in admission. Retain
        # only immutable identity of the lane; no additional inspect per call.
        self.lane_inspect_identities[spec['service']] = lane_inspect_identity(container)
        return container

    @contextlib.contextmanager
    def capture_context_owner_admission(self,spec):
        """Private same-thread capture spanning this existing lease only.

        Reaper/status inspections never publish a readiness observation for
        another thread. Cold-load retries replace only this capture.
        """
        if getattr(self.context_owner_admissions,'current',None) is not None:
            raise AdmissionError(503,'BACKEND_CONTEXT_OWNER_ADMISSION_NESTED')
        capture={'spec':spec,'observation':None}
        self.context_owner_admissions.current=capture
        try:
            yield capture
        finally:
            del self.context_owner_admissions.current

    def context_owner_observation(self,spec,capture):
        if (getattr(self.context_owner_admissions,'current',None) is not capture
                or not isinstance(capture,dict) or capture.get('spec') is not spec
                or not isinstance(capture.get('observation'),dict)):
            raise AdmissionError(503,'BACKEND_CONTEXT_OWNER_ADMISSION_UNVERIFIED')
        value = capture['observation']
        if value['source_association']=='MATCH':
            # Reject a changed exact source within the existing lease. Do not
            # silently downgrade its verified association to a fresh budget.
            try:
                current = hashlib.sha256(Path(spec['_context_source_path']).read_bytes()).hexdigest()
            except (OSError,KeyError) as error:
                raise AdmissionError(503,'BACKEND_CONTEXT_OWNER_SOURCE_UNAVAILABLE') from error
            if not hmac.compare_digest(value['source_sha256'],current):
                raise AdmissionError(409,'BACKEND_CONTEXT_OWNER_SOURCE_CHANGED')
        return dict(value)

    def lane_resource_observation(self,spec):
        identity = self.lane_inspect_identities.get(spec['service'])
        if identity is None:
            return None
        try:
            parent = parent_cgroup_folder()
        except (AdmissionError,OSError,ValueError,subprocess.TimeoutExpired):
            return None
        result = lane_resource_snapshot(parent,identity)
        return result if self.lane_inspect_identities.get(spec['service']) == identity else None

    def _running_state(self, spec, *, context_owner_out=None):
        try:
            container=(self._inspect(spec) if context_owner_out is None else
                       self._inspect(spec,context_owner_out=context_owner_out))
            return container.get('State',{})
        except AdmissionError:
            # A crash between Compose stop/create can leave just the target
            # absent. Only a real SWITCHING marker and a positive Docker
            # absence observation allow the other models/Gate to recover.
            if self.adapter_folder is not None and spec["service"] in ("qwen35","coder"):
                try:read_adapter_route(self.adapter_folder,spec["service"])
                except AdmissionError as route_error:
                    if route_error.code=="ADAPTER_SWITCH_RECOVERY_REQUIRED":
                        existing=self._run("ps","-a","--filter","name=^/ai-"+spec["service"]+"$","--format","{{.ID}}")
                        if existing=="":return {'Running':False}
            raise

    def running(self, spec):
        # Residency is separate from admission. An unhealthy resident is
        # still running and must not be treated as an absent/cold model.
        return self._running_state(spec).get('Running') is True

    def running_for_admission(self, spec):
        """Use the same validated Docker inspect, not a second stale cache."""
        capture=getattr(self.context_owner_admissions,'current',None)
        capturing=(capture is not None and capture.get('spec') is spec)
        observed={} if capturing else None
        if capturing:
            capture['observation']=None
        state=(self._running_state(spec,context_owner_out=observed) if capturing else
               self._running_state(spec))
        def ready():
            if capturing:
                if not observed:
                    raise AdmissionError(503,'BACKEND_CONTEXT_OWNER_ADMISSION_UNVERIFIED')
                capture['observation']=dict(observed)
            return True
        if not isinstance(state, dict) or type(state.get('Running')) is not bool:
            raise AdmissionError(503, 'BACKEND_STATE_UNVERIFIED')
        if state['Running'] is False:
            return False
        health = state.get('Health')
        if 'Health' in state:
            status = health.get('Status') if isinstance(health, dict) else None
            if status == 'healthy':
                return ready()
            if status == 'unhealthy':
                raise AdmissionError(503, 'BACKEND_UNHEALTHY')
            if status == 'starting':
                raise AdmissionError(503, 'BACKEND_HEALTH_STARTING')
            raise AdmissionError(503, 'BACKEND_HEALTH_UNVERIFIED')
        # The older managed Compose has no Docker healthcheck. Reuse its
        # existing private HTTP health probe rather than assume readiness.
        # The registered shared personal profile requires Docker health.
        if spec.get('parent_cpu_shared') is True or not self.healthy(spec):
            raise AdmissionError(503, 'BACKEND_HEALTH_UNVERIFIED')
        return ready()

    def _clear_stale_private_socket(self, spec):
        """Remove only an orphan Unix listener left by a stopped backend.

        Docker stop does not necessarily unlink llama-server's bound pathname.
        A subsequent start then exits before readiness while leaving its old
        socket visible. Never unlink a live, non-socket or ambiguous endpoint.
        """
        path = spec.get('backend_socket')
        if not path:
            return
        expected = str(Path(BACKEND_UNIX_DIRECTORY) / (spec['service'] + '.sock'))
        if path != expected:
            raise AdmissionError(409, 'BACKEND_UNIX_SOCKET_PATH_INVALID')
        try:
            previous = os.lstat(path)
        except FileNotFoundError:
            return
        except OSError as error:
            raise AdmissionError(503, 'BACKEND_UNIX_SOCKET_STAT_FAILED') from error
        if not stat.S_ISSOCK(previous.st_mode):
            raise AdmissionError(409, 'BACKEND_UNIX_SOCKET_TYPE_UNSAFE')
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            client.settimeout(1)
            code = client.connect_ex(path)
        except OSError as error:
            raise AdmissionError(503, 'BACKEND_UNIX_SOCKET_PROBE_FAILED') from error
        finally:
            client.close()
        if code != errno.ECONNREFUSED:
            raise AdmissionError(409, 'BACKEND_UNIX_SOCKET_NOT_STALE')
        # A second physical-container readback is required before removing
        # the exact abandoned inode. Never infer ownership from lease=0.
        if self.running(spec):
            raise AdmissionError(409, 'BACKEND_UNIX_CONTAINER_RESTARTED')
        try:
            current = os.lstat(path)
            if (current.st_dev, current.st_ino) != (previous.st_dev, previous.st_ino):
                raise AdmissionError(409, 'BACKEND_UNIX_SOCKET_CHANGED')
            os.unlink(path)
        except FileNotFoundError as error:
            raise AdmissionError(409, 'BACKEND_UNIX_SOCKET_CHANGED') from error
        except OSError as error:
            raise AdmissionError(503, 'BACKEND_UNIX_SOCKET_REMOVE_FAILED') from error

    def start(self, spec):
        if self.adapter_folder is not None:
            read_adapter_route(self.adapter_folder,spec['service'])
        if not self.running(spec):
            self._clear_stale_private_socket(spec)
            self._run('start', 'ai-'+spec['service'])

    def _backend_slots_idle(self, spec):
        """Independently refuse eviction while llama.cpp is processing.

        An unregistered direct-backend caller does not own a Coordinator
        lease. Zero known leases alone can never prove that Docker stop is
        safe. /slots is a safety observation, not a substitute for network
        isolation or exclusive traffic ownership.
        """
        connection = backend_http_connection(spec, timeout=3)
        try:
            connection.request('GET', '/slots')
            response = connection.getresponse()
            if response.status != 200:
                return False
            validate_native_generation_framing(response)
            raw = response.read(65537)
            declared = response.getheader('Content-Length', None)
            if len(raw) > 65536 or (declared is not None and int(declared) != len(raw)):
                return False
            slots = strict_provider_json(raw.decode('utf-8'))
            return (isinstance(slots, list) and bool(slots)
                    and all(isinstance(slot, dict)
                            and type(slot.get('is_processing')) is bool
                            and not slot['is_processing']
                            for slot in slots))
        except (AdmissionError, OSError, ValueError, TypeError, TimeoutError,
                UpstreamHTTPException):
            return False
        finally:
            connection.close()



    def verify_adapter_route(self,spec,folder):
        """Called under the existing inference lease, including after restart."""
        route=read_adapter_route(folder,spec["service"])
        if spec["service"] not in ("qwen35","coder"):return
        container=self._inspect(spec)
        cmd=container["Config"]["Cmd"]
        flags={"--lora","--lora-scaled","--lora-init-without-apply"}
        if route is None:
            if any(v.split("=")[0] in flags for v in cmd):
                raise AdmissionError(503,"ADAPTER_UNAPPROVED_BACKEND")
            return
        if cmd[-2:]!=["--lora",route["backend_path"]] or any(v.split("=")[0] in flags for v in cmd[:-2]):
            raise AdmissionError(503,"ADAPTER_BACKEND_COMMAND_MISMATCH")
        matches=[m for m in container.get("Mounts",[]) if m.get("Destination")==route["backend_path"]]
        if len(matches)!=1 or matches[0].get("Source")!=route["source_path"] or matches[0].get("RW") is not False:
            raise AdmissionError(503,"ADAPTER_BACKEND_MOUNT_MISMATCH")
        state=self.adapter_state(spec)
        if len(state)!=1 or state[0]["path"]!=route["backend_path"] or state[0]["scale"]!=1.0:
            raise AdmissionError(503,"ADAPTER_RUNTIME_NOT_ACTIVE")
        try:
            st=os.stat(route["source_path"],follow_symlinks=False)
            if not stat.S_ISREG(st.st_mode):raise OSError("not regular")
        except OSError as exc:
            raise AdmissionError(503,"ADAPTER_RUNTIME_ARTIFACT_UNAVAILABLE") from exc
        boot=(container["Id"],container["State"]["StartedAt"],st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns,route["gguf_sha256"])
        if self.adapter_boots.get(spec["service"])!=boot:
            actual=self._run("exec",container["Id"],"sha256sum",route["backend_path"]).split()
            if not actual or actual[0]!=route["gguf_sha256"]:
                raise AdmissionError(503,"ADAPTER_RUNTIME_ARTIFACT_MISMATCH")
            self.adapter_boots[spec["service"]]=boot
        return route

    def adapter_state(self, spec):
        """Actual loaded paths and scales from the existing private llama-server."""
        if not self.running(spec):
            raise AdmissionError(503, "ADAPTER_BACKEND_NOT_RUNNING")
        result=self._adapter_request(spec,"GET","/lora-adapters")
        if not isinstance(result,list) or any(not isinstance(v,dict) or
                type(v.get("id")) is not int or v["id"]<0 or
                not isinstance(v.get("path"),str) or not v["path"].startswith("/") or
                type(v.get("scale")) not in (int,float) or not math.isfinite(v["scale"])
                for v in result):
            raise AdmissionError(503,"ADAPTER_BACKEND_READBACK_INVALID")
        state=[{"id":v["id"],"path":v["path"],"scale":float(v["scale"])} for v in result]
        if len({v["id"] for v in state})!=len(state) or len({v["path"] for v in state})!=len(state):
            raise AdmissionError(503,"ADAPTER_BACKEND_READBACK_INVALID")
        return sorted(state,key=lambda v:v["id"])

    def _adapter_request(self,spec,method,path,body=None,timeout=30):
        connection=backend_http_connection(spec,timeout=timeout)
        try:
            connection.request(method,path,body=None if body is None else json.dumps(body).encode(),
                               headers={"Content-Type":"application/json"})
            response=connection.getresponse()
            raw=response.read(MAX_RESPONSE_BYTES+1)
            if response.status!=200 or len(raw)>MAX_RESPONSE_BYTES:
                raise AdmissionError(503,"ADAPTER_BACKEND_REQUEST_FAILED")
            return json.loads(raw)
        except (OSError,ValueError,TypeError,UpstreamHTTPException) as exc:
            raise AdmissionError(503,"ADAPTER_BACKEND_OUTCOME_UNKNOWN") from exc
        finally:connection.close()

    def apply_adapter_state(self,spec,expected,scales):
        """Apply only already loaded paths, while the existing owner holds the exclusive lock."""
        before=self.adapter_state(spec)
        if before!=expected or not self._backend_slots_idle(spec):
            raise AdmissionError(409,"ADAPTER_BACKEND_CHANGED_OR_BUSY")
        if not isinstance(scales,dict) or set(scales)!={v["id"] for v in before} or any(
                type(s) not in (int,float) or s not in (0,1) for s in scales.values()):
            raise AdmissionError(422,"ADAPTER_SCALE_INVALID")
        target=[{**v,"scale":float(scales[v["id"]])} for v in before]
        if target!=before:
            self._adapter_request(spec,"POST","/lora-adapters",[{"id":v["id"],"scale":v["scale"]} for v in target])
        if self.adapter_state(spec)!=target:
            raise AdmissionError(503,"ADAPTER_SCALE_READBACK_MISMATCH")
        return target

    def adapter_smoke(self,spec):
        # Existing real inference endpoint, no training data or caller input.
        request={"model":spec["model_id"],"messages":[{"role":"user","content":"Reply OK."}],
                 "max_tokens":8,"temperature":0,"stream":False}
        if spec["service"]=="qwen35":
            request["max_tokens"]=64
            request["chat_template_kwargs"]={"enable_thinking":False}
        result=self._adapter_request(spec,"POST","/v1/chat/completions",request,timeout=60)
        try:
            answer=result["choices"][0]["message"]["content"]
            tokens=result["usage"]["completion_tokens"]
            if not isinstance(answer,str) or not answer.strip() or type(tokens) is not int or tokens<=0:
                raise ValueError("invalid smoke")
        except (KeyError,IndexError,TypeError,ValueError) as exc:
            raise AdmissionError(503,"ADAPTER_INFERENCE_NOT_VERIFIED") from exc
        return hashlib.sha256(answer.encode()).hexdigest()

    def stop(self, spec):
        if self.running(spec):
            # Fail closed if direct bypass traffic is still processing or
            # backend slots cannot be verified. A subsequent reaper pass may
            # retry after legitimate work has finished.
            if not self._backend_slots_idle(spec):
                raise AdmissionError(409, 'BACKEND_SLOTS_BUSY_OR_UNVERIFIED')
            self._run('stop', '--time', '30', 'ai-'+spec['service'])

    def healthy(self, spec):
        try:
            conn = backend_http_connection(spec, timeout=3)
            conn.request('GET','/health')
            response = conn.getresponse()
            response.read(4096)
            conn.close()
            return response.status == 200
        except OSError:
            return False


# Keep the existing common lock inode for lifecycle/adapter operations and
# old checkpoints. Scope execution only for the registered two-model pair.
TRAINING_LOCK_SCOPES = ("writer", "coder", "qwen35")

def scoped_lock_path(folder, scope):
    if scope not in TRAINING_LOCK_SCOPES:
        raise AdmissionError(422, "TRAINING_RESOURCE_SCOPE_INVALID")
    return Path(folder) / ("model-resource-" + scope + "-v2.lock")


def scoped_training_locks_ready(folder):
    present = []
    for scope in TRAINING_LOCK_SCOPES:
        path = scoped_lock_path(folder, scope)
        try:
            st = path.lstat()
        except FileNotFoundError:
            present.append(False)
            continue
        except OSError as exc:
            raise AdmissionError(503, "MODEL_RESOURCE_LOCK_UNAVAILABLE") from exc
        if (not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid()
                or st.st_mode & 0o077 or st.st_nlink != 1):
            raise AdmissionError(503, "MODEL_RESOURCE_LOCK_INVALID")
        present.append(True)
    if any(present) and not all(present):
        raise AdmissionError(503, "TRAINING_RESOURCE_SCOPE_INCOMPLETE")
    return all(present)


@contextlib.contextmanager
def model_resource_lock(folder, *, exclusive=False, initialize=False, scope=None):
    """Kernel exclusion in the existing private Gate state volume.

    A shared holder covers an inference or lifecycle effect. An exclusive
    holder prevents new model effects while held. This primitive is not
    training authorization; the owner must also validate rights, durable
    orphan state, physical resources and the executing trainer.
    """
    if exclusive and initialize:
        raise AdmissionError(422, 'TRAINING_RESOURCE_LOCK_INITIALIZATION_DENIED')
    flags = os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC
    if initialize:
        flags |= os.O_CREAT
    try:
        fd = os.open(Path(folder) / 'model-resource-v1.lock' if scope is None else scoped_lock_path(folder, scope), flags, 0o600)
    except OSError as error:
        raise AdmissionError(503, 'MODEL_RESOURCE_LOCK_UNAVAILABLE') from error
    try:
        st = os.fstat(fd)
        if (not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid() or
                st.st_mode & 0o077 or st.st_nlink != 1):
            raise AdmissionError(503, 'MODEL_RESOURCE_LOCK_INVALID')
        try:
            fcntl.flock(fd, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
                        | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise AdmissionError(429, 'MODEL_RESOURCE_LEASE_BUSY') from error
        except OSError as error:
            raise AdmissionError(503, 'MODEL_RESOURCE_LOCK_UNAVAILABLE') from error
        yield fd
    finally:
        os.close(fd)


@contextlib.contextmanager
def training_execution_lock(folder, model):
    """One training writer, exclusive target model, shared common lifecycle.
    Global-exclusive maintenance/adapter operations still cannot overlap.
    A legacy Gate retains the original global-exclusive behavior.
    """
    if not scoped_training_locks_ready(folder):
        with model_resource_lock(folder, exclusive=True) as common:
            yield common, None
        return
    if model not in ("coder", "qwen35"):
        raise AdmissionError(422, "TRAINING_RESOURCE_SCOPE_INVALID")
    with model_resource_lock(folder) as common:
        with model_resource_lock(folder, exclusive=True, scope="writer"):
            with model_resource_lock(folder, exclusive=True, scope=model) as target:
                yield common, target


def validate_training_coexecution_capacity(*, owner_limit, owner_swap_limit,
                                          model_limit, high, current, swap,
                                          cold):
    # Require actual hard child ceilings, not a snapshot or estimated
    # reservation alone. Leave 2 GiB of the existing parent high for Gate,
    # transitions and overhead. Do not change the parent limit.
    gib = 1024 ** 3
    if (not all(type(x) is int and x >= 0 for x in
                (owner_limit, owner_swap_limit, model_limit, high, current, swap))
            or not owner_limit or owner_swap_limit != owner_limit
            or not model_limit or owner_limit + model_limit + 2*gib > high
            or swap != 0):
        raise AdmissionError(429, "TRAINING_COEXECUTION_CAPACITY_UNVERIFIED")
    if current + (model_limit if cold else 0) + gib > high:
        raise AdmissionError(429, "TRAINING_COEXECUTION_HEADROOM_LOW")
    return True


# Optional content-free telemetry is additive to the existing v1 metric journal.
_NATIVE_METRIC_FIELDS = ('first_generation_ms', 'prompt_tokens', 'reasoning_tokens',
                         'cached_prompt_tokens', 'backend_prefill_ms', 'backend_decode_ms')


def _provider_metric_number(value, *, fractional=False):
    if ((type(value) is int or (fractional and type(value) is float))
            and 0 <= value <= 86_400_000 and math.isfinite(value)):
        return value
    return None


def reconcile_sample_metrics(sample):
    """Retain only coherent optional observations, including restored v1 rows.

    A valid individual number is not proof of a valid dependent measurement.
    Keep independently observed duration and token counts, but never publish
    impossible reasoning/cache/first-generation values as performance data.
    Older missing fields remain unknown; this does not rewrite a loaded journal.
    """
    elapsed = sample.get('elapsed_ms')
    first = sample.get('first_token_ms')
    generation = sample.get('first_generation_ms')
    if (first is not None and generation is not None and generation > first):
        sample['first_token_ms'] = sample['first_generation_ms'] = None
    else:
        if first is not None and first > elapsed:
            sample['first_token_ms'] = None
        if generation is not None and generation > elapsed:
            sample['first_generation_ms'] = None
    # The four native llama.cpp providers report sequential prompt and
    # generation durations from one request's timestamps. Gate elapsed_ms
    # includes both and is floored to integer milliseconds; the backend
    # clamps its smallest decode interval to 1 microsecond. Do not impose
    # this provider-specific contract on historical compatibility routes.
    if sample.get('model') in INFERENCE_SUPPORT_MODELS:
        timing_limit = elapsed + 1.001
        prefill = sample.get('backend_prefill_ms')
        decode = sample.get('backend_decode_ms')
        if prefill is not None and prefill > timing_limit:
            sample['backend_prefill_ms'] = None
        if decode is not None and decode > timing_limit:
            sample['backend_decode_ms'] = None
        prefill = sample.get('backend_prefill_ms')
        decode = sample.get('backend_decode_ms')
        if prefill is not None and decode is not None and prefill + decode > timing_limit:
            sample['backend_prefill_ms'] = sample['backend_decode_ms'] = None
    for detail, total in (('reasoning_tokens','output_tokens'),('cached_prompt_tokens','prompt_tokens')):
        value, limit = sample.get(detail), sample.get(total)
        if value is not None and (limit is None or value > limit):
            sample[detail] = None
    return sample


def provider_usage_counts(payload):
    """Individual observed counts for existing budget refusal, not metering."""
    usage = payload.get('usage')
    if not isinstance(usage,dict):
        return None,None
    return (_provider_metric_number(usage.get('prompt_tokens')),
            _provider_metric_number(usage.get('completion_tokens')))


def explicit_provider_total_tokens_conflict(payload):
    """Omitted total is not proof; an explicit total must agree with counts."""
    usage = payload.get('usage')
    if not isinstance(usage, dict) or 'total_tokens' not in usage:
        return False
    pt, ct = provider_usage_counts(payload)
    total = _provider_metric_number(usage['total_tokens'])
    return total is None or pt is None or ct is None or total != pt + ct


def reconcile_provider_cache(metrics):
    # Two explicit provider cache counters may corroborate, never infer one
    # from the other or treat an inconsistent counter as physical KV proof.
    cached=metrics.get('cached_prompt_tokens')
    reported=metrics.get('_provider_cache_n')
    raw_cached=metrics.get('_provider_usage_cache_n')
    pt=metrics.get('prompt_tokens')
    if (raw_cached is not None and reported is not None and raw_cached!=reported
            or pt is not None and any(v is not None and v>pt for v in (raw_cached,reported))):
        metrics['_provider_cache_counter_conflict']=True
    if cached is not None and reported is not None and cached!=reported:
        metrics['cached_prompt_tokens']=None
    if metrics.get('_provider_cache_counter_conflict') is True:
        metrics['cached_prompt_tokens']=None
    return metrics


def observed_provider_metrics(payload):
    """Only consistent provider-reported numbers; no inherited invalid fields."""
    result = {}
    if 'usage' in payload:
        usage = payload.get('usage')
        pt,ct = provider_usage_counts(payload)
        token_details = usage.get('completion_tokens_details') if isinstance(usage,dict) else None
        prompt_details = usage.get('prompt_tokens_details') if isinstance(usage,dict) else None
        # total_tokens is optional in older providers. If explicitly supplied
        # and contradictory, individual values cannot certify total usage.
        if explicit_provider_total_tokens_conflict(payload):
            # A valid numeric but contradictory tuple is an affirmative
            # accounting conflict, not just an absent/invalid counter.
            # Keep the existing distinction for malformed or missing fields.
            if pt is not None and ct is not None and _provider_metric_number(usage.get('total_tokens')) is not None:
                result['_provider_terminal_accounting_conflict']=True
            pt=ct=None
        result['prompt_tokens'] = pt
        result['output_tokens'] = ct
        # The standard native completion detail and the existing client
        # compatibility alias are two observations of the same count. Treat
        # missing fields as unknown, but never certify an explicit malformed,
        # contradictory or impossible count from either alias.
        reasoning_reports=[]
        if isinstance(usage,dict) and 'thinking_tokens' in usage:
            reasoning_reports.append(_provider_metric_number(usage['thinking_tokens']))
        if isinstance(token_details,dict) and 'reasoning_tokens' in token_details:
            reasoning_reports.append(_provider_metric_number(token_details['reasoning_tokens']))
        if reasoning_reports and any(v is None or v!=reasoning_reports[0] or ct is not None and v>ct
                                     for v in reasoning_reports):
            result['_provider_reasoning_counter_conflict']=True
            result['reasoning_tokens']=None
        else:
            result['reasoning_tokens']=reasoning_reports[0] if reasoning_reports and ct is not None else None
        cached = _provider_metric_number(prompt_details.get('cached_tokens')) if isinstance(prompt_details,dict) else None
        result['_provider_usage_cache_n']=cached
        result['cached_prompt_tokens'] = cached if cached is not None and pt is not None and cached <= pt else None
    if 'timings' in payload:
        timings = payload.get('timings')
        for name,key in (('backend_prefill_ms','prompt_ms'),('backend_decode_ms','predicted_ms')):
            result[name] = _provider_metric_number(timings.get(key),fractional=True) if isinstance(timings,dict) else None
        # Internal comparison-only value; never added to the journal schema.
        result['_provider_cache_n']=_provider_metric_number(timings.get('cache_n')) if isinstance(timings,dict) else None
        result['_provider_prompt_n']=_provider_metric_number(timings.get('prompt_n')) if isinstance(timings,dict) else None
        result['_provider_predicted_n']=_provider_metric_number(timings.get('predicted_n')) if isinstance(timings,dict) else None
    if any(type(result.get(k)) is int and result[k]>0 for k in ('_provider_usage_cache_n','_provider_cache_n')):
        result['_provider_positive_cache_observed']=True
    return reconcile_provider_cache(result)


NATIVE_CACHE_OBSERVATION_SCHEMA='gace.ai-core.native-cache-observation/v1'


def native_cache_observation(cache_prompt_requested, preflight_input_tokens, metrics):
    """Observable same-request accounting only, not physical KV verification.

    b13409 server-context.cpp L4175-4257 sets n_past=0 when cache_prompt
    is false; L4363-4370 records cached prefix and resets processed count.
    server-common.cpp L149-159 reports actual cache_n/prompt_n/predicted_n.
    Do not infer processed tokens from subtraction or certify an off/on
    experiment with inconsistent, partial or unbound provider counters.
    """
    def integer(key):return _provider_metric_number(metrics.get(key))
    request=cache_prompt_requested if type(cache_prompt_requested) is bool else None
    preflight=preflight_input_tokens if type(preflight_input_tokens) is int and preflight_input_tokens>0 else None
    pt,ct=integer('prompt_tokens'),integer('output_tokens')
    uc,tc=integer('_provider_usage_cache_n'),integer('_provider_cache_n')
    pn,dn=integer('_provider_prompt_n'),integer('_provider_predicted_n')
    positive=metrics.get('_provider_positive_cache_observed') is True or any(v is not None and v>0 for v in (uc,tc))
    cache_conflict=(metrics.get('_provider_cache_counter_conflict') is True
                    or uc is not None and tc is not None and uc!=tc
                    or pt is not None and pt>0 and any(v is not None and v>=pt for v in (uc,tc)))
    cache_count=uc if not cache_conflict and uc is not None and uc==tc and pt is not None else None
    alignment=('UNKNOWN' if pt is None or preflight is None else 'MATCH' if pt==preflight else 'MISMATCH')
    partition=('UNKNOWN' if pt is None or cache_count is None or pn is None
               else 'MATCH' if pn>0 and pn+cache_count==pt else 'MISMATCH')
    decoded=('UNKNOWN' if ct is None or dn is None else 'MATCH' if ct==dn else 'MISMATCH')
    if request is False and positive:policy='OFF_POSITIVE_REPORTED'
    elif request is False and cache_count==0:policy='OFF_ZERO_REPORTED'
    elif request is True and cache_count is not None:policy='ON_REUSE_REPORTED' if cache_count>0 else 'ON_ZERO_REPORTED'
    else:policy='UNKNOWN'
    contradiction=(cache_conflict or policy=='OFF_POSITIVE_REPORTED' or 'MISMATCH' in (alignment,partition,decoded)
                   or metrics.get('_provider_terminal_accounting_conflict') is True)
    complete=(not contradiction and alignment==partition==decoded=='MATCH' and cache_count is not None
              and request is not None and ct is not None and ct>0)
    return {'schema':NATIVE_CACHE_OBSERVATION_SCHEMA,'status':'CONTRADICTORY' if contradiction else 'CONSISTENT_REPORTED' if complete else 'INCOMPLETE',
            'cache_prompt_requested':request,'preflight_input_tokens':preflight,
            'provider_prompt_tokens':pt,'provider_output_tokens':ct,
            'provider_usage_cached_tokens':uc,'provider_timing_cached_tokens':tc,
            'provider_prefill_processed_tokens':pn,'provider_timing_output_tokens':dn,
            'provider_cache_counter_conflict':cache_conflict,'provider_positive_cache_observed':positive,
            'matched_cached_tokens':cache_count,'prompt_alignment_status':alignment,
            'prefill_partition_status':partition,'decode_counter_status':decoded,'cache_intent_status':policy,
            'physical_kv_bytes':None,'physical_cache_verified':False,'formal_acceptance_claimed':False}


class NativeTerminalMetrics:
    """Keep only terminal provider measurements for admitted native streams.

    An interim delta's usage/timings, even numeric, are not a completed
    inference measurement. A finish chunk or an explicit usage-only chunk
    can start the terminal accounting suffix. Later generated choices reset
    it. An explicit invalid receipt replaces previous values with unknown.
    This observes the existing SSE wire; no model invocation or content store.
    """
    def __init__(self):
        self.values={}
        self.terminal=False
        self.reported={}
        self.conflicting=set()
        # Real generated segments anywhere in this response are distinct
        # from the resettable terminal accounting suffix.
        self.generated_observed=False

    def invalidate(self):
        self.values.clear()
        self.reported.clear()
        self.conflicting.clear()
        self.terminal=False

    def observe(self,payload,*,generated=None):
        # Reuse the handler's existing token-kind observation when supplied.
        # This is not a token count, only evidence that output is nonempty.
        if generated is None:
            generated=observed_stream_token_kinds(payload)[1]
        self.generated_observed = self.generated_observed or generated
        # Match the admitted native SSE contract: explicit null is not an
        # error and must not clear valid terminal measurements or conflicts.
        if payload.get('error') is not None:
            self.invalidate()
            return
        choices=payload.get('choices')
        if isinstance(choices,list):
            if choices:
                if self.terminal and generated:
                    self.invalidate()
                if not all(isinstance(choice,dict) and choice.get('finish_reason') in
                        ('stop','length','tool_calls','function_call','content_filter') for choice in choices):
                    # Even a premature finish or usage-only event is superseded
                    # if the provider resumes a choice before actual transport end.
                    self.invalidate()
                    return
                self.terminal=True
            elif 'usage' in payload:
                self.terminal=True
        elif 'choices' in payload:
            self.invalidate()
            return
        if self.terminal:
            observed=observed_provider_metrics(payload)
            # A terminal usage-only duplicate may omit the optional details
            # while repeating the same complete positive base counts. Mere
            # omission in that same suffix does not contradict measurements
            # already observed. Explicit null/invalid detail, changed/missing
            # base counts and terminal conflicts retain the old fail-closed
            # behavior; do not assemble incomplete usage or infer new data.
            usage=payload.get('usage')
            if (isinstance(usage,dict) and (observed.get('prompt_tokens') or 0)>0
                    and (observed.get('output_tokens') or 0)>0
                    and observed['prompt_tokens']==self.values.get('prompt_tokens')
                    and observed['output_tokens']==self.values.get('output_tokens')):
                if 'prompt_tokens_details' not in usage:
                    observed.pop('_provider_usage_cache_n',None)
                    observed.pop('cached_prompt_tokens',None)
                if 'completion_tokens_details' not in usage and 'thinking_tokens' not in usage:
                    observed.pop('reasoning_tokens',None)
            # Native admission already measured positive input tokens.
            # A visible/reasoning/tool segment proves at least one generated
            # token, even when no final provider token count is available.
            # Do not certify an impossible zero count or rate, including
            # contradictory duplicates in the same terminal suffix. Preserve
            # the independent valid count and existing stream/lease outcome.
            if observed.get('prompt_tokens') == 0:
                self.conflicting.add('prompt_tokens')
            if self.generated_observed and observed.get('output_tokens') == 0:
                self.conflicting.add('output_tokens')
            # A contradictory measured total cannot certify either observed
            # component even if a later report in this suffix looks coherent.
            # A subsequent actual generated choice resets the suffix normally.
            if observed.get('_provider_terminal_accounting_conflict') is True:
                self.conflicting.update(('prompt_tokens','output_tokens'))
            if observed.get('_provider_reasoning_counter_conflict') is True:
                self.conflicting.add('reasoning_tokens')
            # Once generation has stopped, later terminal receipts can fill
            # missing fields or duplicate equal counters, but contradictory
            # explicit numeric reports cannot certify a measured rate. Keep
            # the conflict sticky until actual subsequent generation resets
            # this terminal suffix. Do not compare cumulative interim usage.
            fields=('prompt_tokens','output_tokens','reasoning_tokens',
                    'backend_prefill_ms','backend_decode_ms','_provider_usage_cache_n',
                    '_provider_cache_n','_provider_prompt_n','_provider_predicted_n')
            for key in fields:
                value=observed.get(key)
                if value is not None:
                    if key in self.reported and self.reported[key]!=value:
                        self.conflicting.add(key)
                    self.reported[key]=value
            self.values.update(observed)
            for key in self.conflicting:
                self.values[key]=None
            if 'prompt_tokens' in self.conflicting:
                self.values['cached_prompt_tokens']=None
            if 'output_tokens' in self.conflicting:
                self.values['reasoning_tokens']=None
            if self.conflicting.intersection(('_provider_usage_cache_n','_provider_cache_n')):
                self.values['_provider_cache_counter_conflict']=True
                self.values['cached_prompt_tokens']=None
            if self.conflicting.intersection(('prompt_tokens','output_tokens','_provider_prompt_n','_provider_predicted_n')):
                self.values['_provider_terminal_accounting_conflict']=True
            reconcile_provider_cache(self.values)

    def snapshot(self):
        return reconcile_provider_cache(dict(self.values))


def native_completion_choices_valid(payload, *, streaming):
    """One admitted native completion; old omitted indexes remain compatible."""
    if 'choices' not in payload:
        return streaming  # Older metadata-only events need no choice.
    choices = payload['choices']
    return (isinstance(choices, list)
            and (len(choices) <= 1 if streaming else len(choices) == 1)
            and all(isinstance(choice, dict) and ('index' not in choice
                    or type(choice['index']) is int and choice['index'] == 0)
                    for choice in choices))


def observed_stream_token_kinds(payload):
    """Visible content TTFT and earliest native generated segment are distinct."""
    content = False
    generated = False
    choices = payload.get('choices')
    if not isinstance(choices,list): return content,generated
    for choice in choices:
        delta = choice.get('delta') if isinstance(choice,dict) else None
        if not isinstance(delta,dict): continue
        visible = isinstance(delta.get('content'),str) and bool(delta['content'])
        content = content or visible
        generated = generated or visible or any(isinstance(delta.get(key),str) and bool(delta[key])
                                                  for key in ('reasoning_content','reasoning'))
        calls = delta.get('tool_calls')
        if isinstance(calls,list):
            for call in calls:
                if not isinstance(call,dict): continue
                fn = call.get('function')
                if isinstance(fn,dict) and any(isinstance(fn.get(key),str) and bool(fn[key])
                                                 for key in ('name','arguments')):
                    generated = True
    return content,generated


class Coordinator:
    """All model-specific API listeners share one lease/capacity owner."""
    def __init__(self, specs, driver, max_loaded=2, max_active=2, idle_seconds=120,
                 start_timeout=180, clock=time.monotonic,
                 handoff_budget_check=None, restore_warm=False, personal_model_resource_profile=False,
                 small_model_benchmark_max_requests=None):
        if not (1 <= max_loaded <= len(specs) and 1 <= max_active <= max_loaded):
            raise ValueError('INVALID_ADMISSION_LIMITS')
        if type(personal_model_resource_profile) is not bool:
            raise ValueError('INVALID_PERSONAL_RESOURCE_PROFILE')
        profiles = {s.get('shared_parent_profile') for s in specs.values()}
        shared_profile = next(iter(profiles)) if len(profiles) == 1 else None
        shared = bool(specs) and all(s.get('parent_cpu_shared') is True for s in specs.values())
        benchmark = small_model_benchmark_max_requests
        if benchmark is not None and (not personal_model_resource_profile or not shared
                or shared_profile != CONTABO_SHARED_PARENT_PROFILE or type(benchmark) is not int
                or not 1 <= benchmark <= 4 or max_active != benchmark):
            raise ValueError('INVALID_SHARED_PARENT_CPU_POLICY')
        if personal_model_resource_profile:
            if __package__:
                from .personal_inference_profile import validate_personal_model_spec
            else:
                from personal_inference_profile import validate_personal_model_spec
            if max_active > 2 and benchmark is None:
                raise ValueError('INVALID_PERSONAL_RESOURCE_PROFILE')
            for model, spec in specs.items():
                validate_personal_model_spec(model, spec)
        self.personal_model_resource_profile = personal_model_resource_profile
        self.parent_cpu_shared = shared
        self.shared_parent_profile = shared_profile if shared else None
        self.small_model_benchmark_max_requests = benchmark
        if any(s.get('parent_cpu_shared') for s in specs.values()) and (
                not self.parent_cpu_shared or not personal_model_resource_profile
                or not valid_shared_personal_models(specs) or max_loaded != 4
                or shared_profile not in SHARED_PARENT_PROFILES):
            raise ValueError('INVALID_SHARED_PARENT_CPU_POLICY')
        if personal_model_resource_profile and 'dasd4b' in specs and specs['dasd4b'].get('warm') is not False:
            raise ValueError('DASD_ON_DEMAND_WARM_FORBIDDEN')
        self.specs, self.driver = specs, driver
        self.restore_warm = restore_warm
        self.max_loaded, self.max_active = max_loaded, max_active
        self.transitioning = set()  # cold-loading model; prohibit another cold transition
        self.idle_seconds, self.start_timeout, self.clock = idle_seconds, start_timeout, clock
        self.lock = threading.RLock()
        self.active = {name:0 for name in specs}
        self.used = {name:None for name in specs}
        self.semaphore = threading.BoundedSemaphore(max_active)
        self.wait_condition = threading.Condition(self.lock)
        self.waiters = []  # bounded waiting queue shared by all model APIs
        self.waiter_clients = {}  # opaque caller labels; not a security boundary
        self.waiter_models = {}
        self.waiter_admissions = {}
        # Optional, owner-scoped cancel capability; no new persistent owner.
        # A fresh epoch rejects pre-restart IDs without replaying old work.
        self.admission_epoch = secrets.token_hex(16)
        self.admission_epoch_wall = time.time()
        self.admission_epoch_clock = self.clock()
        self.admission_attempts = {}  # bounded active + terminal tombstones
        self.waiter_inflight = set()  # cold loads must not block unrelated READY requests
        self.last_served_client = None
        self.last_served_model_client = {m:None for m in self.specs}
        self.handoff = None  # bounded, single temporary third-model slot
        self.handoff_budget_check = handoff_budget_check or self._verify_handoff_budget
        self.lease_journal = None
        self.resource_folder = None
        self.scoped_training = False
        self.resource_instance = None
        self.resource_source = None
        self.resource_leases = {}
        self.handoff_journal = None
        self.orphaned = set()
        self.orphan_idle_samples = {}
        # Bounded, content-free actual inference samples shared across all Gates.
        self.metric_samples = deque(maxlen=256)
        self.metric_lock = threading.Lock()
        self.metric_journal = None
        self.metric_journal_state = 'IN_MEMORY'

    def record_inference(self, model, elapsed_ms, success, *,
                         first_token_ms=None, output_tokens=None, provider_metrics=None, lane_observation=None,
                         cache_observation=None):
        """Store numeric facts and fixed observation labels, never client/content."""
        if model not in self.specs:
            return
        sample = {'model': model, 'elapsed_ms': max(0, int(elapsed_ms)),
                  'success': bool(success), 'first_token_ms': _provider_metric_number(first_token_ms),
                  'output_tokens': _provider_metric_number(output_tokens)}
        provider_metrics = provider_metrics or {}
        for field in _NATIVE_METRIC_FIELDS:
            sample[field] = _provider_metric_number(provider_metrics.get(field),
                            fractional=field in ('backend_prefill_ms','backend_decode_ms'))
        reconcile_sample_metrics(sample)
        # Extend the existing in-memory sample only. Old schema-v1 readers
        # strictly reject new keys, so never persist new resource fields.
        if success:
            sample.update(validate_lane_receipt(lane_observation)['metrics'])
            if isinstance(cache_observation,dict) and cache_observation.get('schema')==NATIVE_CACHE_OBSERVATION_SCHEMA:
                sample['native_cache_observation']=cache_observation
                if cache_observation['status']=='CONTRADICTORY':
                    sample['cached_prompt_tokens']=None
        with self.metric_lock:
            self.metric_samples.append(sample)
            self._persist_metric_samples()

    def configure_metrics(self, folder):
        """Keep bounded, content-free samples through Gate image restarts.

        This uses the existing private Gate state volume, never a new service,
        credential or raw request log. Damaged telemetry never blocks inference.
        """
        path = Path(folder) / 'inference-metrics-v1.json'
        with self.metric_lock:
            self.metric_samples.clear()
            self.metric_journal = path
            self.metric_journal_state = 'READY'
            try:
                fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            except FileNotFoundError:
                return
            except OSError:
                self.metric_journal_state = 'READ_FAILED'
                return
            try:
                with os.fdopen(fd, 'rb') as stream:
                    raw = stream.read(262145)
                if len(raw) > 262144:
                    raise ValueError('METRIC_FILE_TOO_LARGE')
                # Saved counters have the same ambiguity boundary as live
                # provider observations. Reject duplicate members rather
                # than certifying the last value after a Gate restart.
                payload = strict_provider_json(raw.decode('utf-8'))
                samples = payload['samples']
                if (type(payload.get('schema')) is not int or
                        payload['schema'] != 1 or
                        not isinstance(samples, list) or len(samples) > 256):
                    raise ValueError('METRIC_SCHEMA_INVALID')
                for sample in samples:
                    required = {'model', 'elapsed_ms', 'success', 'first_token_ms', 'output_tokens'}
                    if (not isinstance(sample,dict) or not required <= set(sample)
                            or set(sample)-required-set(_NATIVE_METRIC_FIELDS)):
                        raise ValueError('METRIC_FIELDS_INVALID')
                    for field in _NATIVE_METRIC_FIELDS:
                        # Older same-schema observations remain UNKNOWN, not
                        # zero or retroactively inferred from visible TTFT.
                        sample.setdefault(field,None)
                    if (sample['model'] not in self.specs or
                            type(sample['elapsed_ms']) is not int or
                            not 0 <= sample['elapsed_ms'] <= 86_400_000 or
                            type(sample['success']) is not bool):
                        raise ValueError('METRIC_VALUES_INVALID')
                    for field in ('first_token_ms', 'output_tokens', *_NATIVE_METRIC_FIELDS):
                        v = sample[field]
                        if v is not None and _provider_metric_number(v,
                                fractional=field in ('backend_prefill_ms','backend_decode_ms')) is None:
                            raise ValueError('METRIC_VALUES_INVALID')
                    reconcile_sample_metrics(sample)
                self.metric_samples.extend(samples)
            except (OSError, UnicodeError, ValueError, TypeError, KeyError, RecursionError):
                self.metric_journal_state = 'CORRUPT'
                self.metric_samples.clear()

    def _persist_metric_samples(self):
        if self.metric_journal is None:
            return
        # Called only under metric_lock. Atomic replace prevents partial
        # JSON when Gate is terminated, and samples never contain text.
        temp = self.metric_journal.with_suffix('.tmp')
        payload = json.dumps({'schema': 1, 'samples': [
            {k:v for k,v in row.items() if k not in LANE_RESOURCE_FIELDS and k!='native_cache_observation'} for row in self.metric_samples]},
                             separators=(',', ':'), sort_keys=True).encode('utf-8')
        try:
            fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC |
                         os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, 'wb') as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, self.metric_journal)
            self.metric_journal_state = 'READY'
        except OSError:
            # Never fail a successful inference because observability is
            # temporarily unwritable. Expose the loss of persistence.
            self.metric_journal_state = 'WRITE_FAILED'

    def metrics_snapshot(self):
        """Nearest-rank p50/p95 from a bounded window of completed requests."""
        with self.metric_lock:
            samples = list(self.metric_samples)
        def percentile(values, fraction):
            if not values:
                return None
            ordered = sorted(values)
            return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]
        result = {}
        for model in self.specs:
            own = [x for x in samples if x['model'] == model]
            successful = [x for x in own if x['success']]
            durations = [x['elapsed_ms'] for x in successful]
            first = [x['first_token_ms'] for x in successful
                     if x['first_token_ms'] is not None]
            rates = [round(1000*x['output_tokens']/x['elapsed_ms'], 2)
                     for x in successful if x['output_tokens'] is not None
                     and x['elapsed_ms'] > 0]
            result[model] = {'completed': len(own),
                             'success': len(successful),
                             'failed': len(own)-len(successful),
                             'latency_ms_p50': percentile(durations, .50),
                             'latency_ms_p95': percentile(durations, .95),
                             'stream_first_token_ms_p50': percentile(first, .50),
                             'stream_first_token_ms_p95': percentile(first, .95),
                             'effective_output_tps_p50': percentile(rates, .50),
                             'effective_output_tps_p95': percentile(rates, .95)}
            for field in _NATIVE_METRIC_FIELDS:
                values = [row.get(field) for row in successful if row.get(field) is not None]
                result[model][field+'_p50'] = percentile(values,.50)
                result[model][field+'_p95'] = percentile(values,.95)
            cache_rows=[row['native_cache_observation'] for row in successful if 'native_cache_observation' in row]
            complete_cache=[row for row in cache_rows if row['status']=='CONSISTENT_REPORTED']
            prefill=[row['provider_prefill_processed_tokens'] for row in complete_cache]
            result[model]['native_cache_observed_samples']=len(cache_rows)
            result[model]['native_cache_consistent_samples']=len(complete_cache)
            result[model]['native_cache_contradictory_samples']=sum(row['status']=='CONTRADICTORY' for row in cache_rows)
            result[model]['native_prefill_processed_tokens_p50']=percentile(prefill,.50)
            result[model]['native_prefill_processed_tokens_p95']=percentile(prefill,.95)
            lanes = [row for row in successful if all(field in row for field in LANE_RESOURCE_FIELDS)]
            result[model]['lane_resource_observed_samples'] = len(lanes)
            for field in LANE_RESOURCE_FIELDS:
                values = [row[field] for row in lanes]
                result[model][field+'_p50'] = percentile(values,.50)
                result[model][field+'_p95'] = percentile(values,.95)
        return {'window_capacity': 256, 'window_completed': len(samples),
                'persistence': self.metric_journal_state,
                'lane_resource_observation_persistence':'IN_MEMORY_ONLY',
                'native_cache_observation_persistence':'IN_MEMORY_ONLY',
                'model_metrics': result}

    def _persist_leases(self):
        if self.lease_journal is None:
            return
        counts = {m: self.active[m] + int(m in self.orphaned)
                  for m in self.specs}
        data = json.dumps({'schema': 1, 'active': counts}, sort_keys=True)
        target = self.lease_journal.with_suffix('.tmp')
        try:
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(target, self.lease_journal)
        except OSError as error:
            raise AdmissionError(503, 'LEASE_JOURNAL_WRITE_FAILED') from error

    def _persist_handoff(self):
        """Persist an owner-bound transaction before making a Docker change."""
        if self.handoff_journal is None:
            return
        state = self.handoff
        record = None
        if state is not None:
            record = {key: state[key] for key in
                      ('from', 'to', 'owner', 'ticket', 'started_target')}
            record['final_action'] = state.get('final_action')
            record['pending'] = state['expires'] is None
            record['deadline_wall'] = (
                time.time() + max(0, state['expires'] - self.clock())
                if state['expires'] is not None else None)
        payload = json.dumps({'schema': 1, 'handoff': record}, sort_keys=True)
        target = self.handoff_journal.with_suffix('.tmp')
        try:
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(target, self.handoff_journal)
            fd = os.open(self.handoff_journal.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError as error:
            raise AdmissionError(503, 'HANDOFF_JOURNAL_WRITE_FAILED') from error

    def _load_handoff(self, folder):
        path = Path(folder) / 'handoff-state.json'
        if path.is_file():
            try:
                payload = json.loads(path.read_text(encoding='utf-8'))
                if not isinstance(payload, dict) or payload.get('schema') != 1:
                    raise ValueError('INVALID_HANDOFF_SCHEMA')
                state = payload['handoff']
                if state is not None:
                    if (not isinstance(state, dict) or
                            set(state) != {'from', 'to', 'owner', 'ticket',
                                           'started_target', 'final_action',
                                           'pending', 'deadline_wall'} or
                            state['from'] not in self.specs or
                            state['to'] not in self.specs or
                            state['from'] == state['to'] or
                            not isinstance(state['owner'], str) or
                            not state['owner'] or len(state['owner']) > 128 or
                            not isinstance(state['ticket'], str) or
                            len(state['ticket']) < 32 or
                            type(state['started_target']) is not bool or
                            type(state['pending']) is not bool or
                            state['final_action'] not in (None, 'complete', 'abort') or
                            (state['deadline_wall'] is not None and
                             (type(state['deadline_wall']) not in (int, float) or
                              not math.isfinite(state['deadline_wall']))) or
                            (not state['pending'] and state['deadline_wall'] is None)):
                        raise ValueError('INVALID_HANDOFF_RECORD')
                    pending = state.pop('pending')
                    wall = state.pop('deadline_wall')
                    # A restart during a cold handoff load cannot assume that
                    # readiness succeeded; force an abort after orphan recovery.
                    state['expires'] = (self.clock() if pending else
                        self.clock() + max(0, wall - time.time()))
                    if pending:
                        state['final_action'] = 'abort'
                    self.handoff = state
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                raise AdmissionError(503, 'HANDOFF_JOURNAL_CORRUPT') from error
        self.handoff_journal = path

    def _verify_training_coexecution(self, model, *, cold):
        if not isinstance(self.driver, ExistingContainerDriver):
            raise AdmissionError(429, "TRAINING_COEXECUTION_CAPACITY_UNVERIFIED")
        try:
            owners = json.loads(self.driver._run("inspect", "ai-core-training-owner"))
            if not isinstance(owners, list) or len(owners) != 1:
                raise ValueError("owner")
            owner = owners[0]
            hc = owner.get("HostConfig") or {}
            labels = (owner.get("Config") or {}).get("Labels") or {}
            if (owner.get("Name") != "/ai-core-training-owner"
                    or owner.get("State", {}).get("Running") is not True
                    or hc.get("CgroupParent") != "ai-core.slice"
                    or labels.get("com.docker.compose.project") != "ai-core-gate"
                    or labels.get("com.docker.compose.service") != "training-owner"):
                raise ValueError("owner")
            folder = parent_cgroup_folder()
            high = int((folder/"memory.high").read_text())
            maximum = int((folder/"memory.max").read_text())
            current = int((folder/"memory.current").read_text())
            swap = int((folder/"memory.swap.current").read_text())
            if not 0 < high <= maximum:
                raise ValueError("parent")
            quota,period=map(int,(folder/"cpu.max").read_text().split())
            # The existing parent is fixed at six CPU equivalents. Never
            # admit joint execution from a memory-only capacity check.
            if (period<=0 or quota!=6*period or
                    int(hc.get("NanoCpus") or 0)!=3_000_000_000 or
                    self.specs[model]["cpu_limit"]!=3 or
                    hc.get("CpusetCpus")!="0-5"):
                raise AdmissionError(429,"TRAINING_COEXECUTION_CPU_BUDGET_UNVERIFIED")
            return validate_training_coexecution_capacity(
                owner_limit=int(hc.get("Memory") or 0),
                owner_swap_limit=int(hc.get("MemorySwap") or 0),
                model_limit=self.specs[model]["memory_limit_bytes"],
                high=high, current=current, swap=swap, cold=cold)
        except AdmissionError:
            raise
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise AdmissionError(429, "TRAINING_COEXECUTION_CAPACITY_UNVERIFIED") from exc

    @contextlib.contextmanager
    def _resource_guard(self, model=None):
        if self.resource_folder is None:
            yield
            return
        with model_resource_lock(self.resource_folder):
            if __package__:
                from .training_control import pending_training_model, writer_status
            else:
                from training_control import pending_training_model, writer_status
            pending = pending_training_model(self.resource_folder)
            if not scoped_training_locks_ready(self.resource_folder):
                if pending is not None:
                    raise AdmissionError(429,"TRAINING_DISPATCH_PENDING")
                if self.scoped_training:
                    raise AdmissionError(503, "TRAINING_RESOURCE_SCOPE_INCOMPLETE")
                yield
                return
            # All global lifecycle effects stay excluded while training.
            # A model-specific caller obtains its own kernel lease.
            if model is not None and model not in self.specs:
                raise AdmissionError(404, "UNKNOWN_MODEL")
            if self.parent_cpu_shared and model is not None:
                # PR12 1714697: serving-only personal models reuse the shared
                # writer exclusion scope instead of opening a nonexistent
                # model-specific training lock. Existing owner/intent rules
                # remain; any pending training blocks this serving profile.
                with model_resource_lock(self.resource_folder, scope="writer"):
                    if pending_training_model(self.resource_folder) is not None:
                        raise AdmissionError(429, "TRAINING_DISPATCH_PENDING")
                    yield
                return
            with model_resource_lock(self.resource_folder, scope=model if model is not None else "writer"):
                # Re-read after acquiring the model lease. A reservation may
                # have been committed while this caller waited for that lease.
                pending = pending_training_model(self.resource_folder)
                if pending is not None and (model is None or model == pending):
                    raise AdmissionError(429, "TRAINING_DISPATCH_PENDING")
                w = writer_status(self.resource_folder)
                target = pending
                if w["kernel_lock"] == "EXCLUSIVE_HELD":
                    r = w["record"]
                    if w["state"] == "ACTIVE" and r:
                        if target is not None and target != r["model"]:
                            raise AdmissionError(503, "TRAINING_DISPATCH_MODEL_MISMATCH")
                        target = r["model"]
                    elif target is None:
                        raise AdmissionError(429, "MODEL_RESOURCE_LEASE_BUSY")
                if target is not None:
                    if model is None or target == model:
                        raise AdmissionError(429, "MODEL_RESOURCE_LEASE_BUSY")
                    # A pending or active 4B job cannot revoke an independent
                    # Coder lease. Both are still subject to verified budgets.
                    with self.lock:
                        if (self.handoff is not None or target in self.running()
                                or target in self.orphaned or target in self.transitioning):
                            raise AdmissionError(429, "TRAINING_GATE_NOT_DRAINED")
                        self._verify_training_coexecution(
                            model, cold=model not in self.running())
                yield

    def prepare_training(self, target=None):
        """Short common transition fence, not a whole-run model exclusion.
        Existing active requests are never interrupted. Retain the other
        idle resident only when hard child and parent budgets are proven.
        """
        with self.lock:
            scoped = self.scoped_training and target in self.specs
            target_waiters = any(self.waiter_models.get(ticket) in (None,target)
                                 for ticket in self.waiters) if scoped else bool(self.waiters)
            if ((self.active[target] if scoped else any(self.active.values()))
                    or target_waiters or self.orphaned or self.transitioning
                    or self.handoff is not None):
                raise AdmissionError(429,"TRAINING_GATE_NOT_DRAINED")
            retain = set()
            if scoped:
                # Never stop the other model just to admit a training job.
                # If its independent ceiling cannot coexist, defer training.
                for other in self.running()-{target}:
                    self._verify_training_coexecution(other, cold=False)
                    retain.add(other)
            for model in sorted(self.running()-retain):
                self.driver.stop(self.specs[model])
                if self.driver.running(self.specs[model]):
                    raise AdmissionError(503,"TRAINING_DRAIN_NOT_CONFIRMED")
            if self.running()-retain:
                raise AdmissionError(503,"TRAINING_DRAIN_NOT_CONFIRMED")

    def configure_recovery(self, folder):
        # Initialize only from the existing coordinator owner. A trainer
        # cannot create a substitute lock or start against an old Gate.
        with model_resource_lock(folder, initialize=True):
            if set(self.specs) == {"coder", "qwen35"}:
                # Initialize only at Gate startup, under the legacy common
                # boundary. A partial or malformed scope never falls back.
                if not scoped_training_locks_ready(folder):
                    for scope in TRAINING_LOCK_SCOPES:
                        with model_resource_lock(folder, initialize=True, scope=scope):
                            pass
                guard = model_resource_lock(folder, exclusive=True, scope="writer")
            elif self.parent_cpu_shared and scoped_training_locks_ready(folder):
                # Serving-only cutover must not rewrite the existing lease
                # journal while an old scoped training writer is active.
                guard = model_resource_lock(folder, exclusive=True, scope="writer")
            else:
                guard = contextlib.nullcontext()
            with guard:
                self._configure_recovery(folder)
                self.resource_folder = Path(folder)
                self.scoped_training = set(self.specs) == {"coder", "qwen35"}
                if isinstance(self.driver,ExistingContainerDriver):self.driver.adapter_folder=self.resource_folder
                self.resource_instance = secrets.token_hex(16)
                self.resource_source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    def adapter_receipt_status(self, model):
        """Authenticated, on-demand readback. No training/load/activation effect."""
        if model not in ("qwen35","coder") or self.resource_folder is None:
            raise AdmissionError(503,"ADAPTER_READBACK_UNAVAILABLE")
        folder=self.resource_folder
        # Use the existing exclusion boundary; never load or evict a model
        # simply to answer a status query.
        with model_resource_lock(folder,exclusive=True):
            route=read_adapter_route(folder,model)
            result={"schema":"gace.ai-core.adapter-status/v1","gate_model":model,
                    "model_id":self.specs[model]["model_id"],"observed_at":int(time.time()),
                    "binding":None,"receipts":[],"live_status":"NOT_VERIFIED","weight_identity":None}
            if route is None:return result
            try:
                from runtime.adapter_receipts import CandidateBinding,StageReceipt,file_hash,read_published_trained,digest
                from runtime.adapter_evaluation import read_evaluation_receipt
                root=Path(route["source_path"]).parent
                raw=json.loads((root/"trained-receipt.json").read_bytes())
                binding=CandidateBinding(**raw["binding"])
                if binding.binding_digest!=route["binding_digest"] or binding.artifact_sha256!=route["peft_artifact_sha256"]:
                    raise ValueError("binding")
                trained=read_published_trained(root,binding,int(time.time()))
                def stage(receipt_digest):
                    p=Path(folder)/("runtime-stage-"+receipt_digest+".json")
                    if file_hash(p)!=receipt_digest:raise ValueError("stage")
                    value=StageReceipt(**json.loads(p.read_bytes()))
                    if value.receipt_digest!=receipt_digest:raise ValueError("stage digest")
                    return value
                promoted=stage(route["promotion_receipt_digest"])
                active=stage(promoted.previous_digest)
                loaded=stage(active.previous_digest)
                p=root/("independent-holdout-"+loaded.previous_digest+".json")
                if file_hash(p)!=loaded.previous_digest:raise ValueError("holdout")
                holdout=StageReceipt(**json.loads(p.read_bytes()))
                ep=root/("independent-eval-"+holdout.evidence_digest+".json")
                if file_hash(ep)!=holdout.evidence_digest:raise ValueError("evaluation")
                plan_digest=json.loads(ep.read_bytes())["plan_digest"]
                holdout=read_evaluation_receipt(root,binding,loaded.previous_digest,plan_digest)
                chain=[trained,holdout,loaded,active,promoted]
                if any(x.binding_digest!=binding.binding_digest or x.result!="PASS" or
                       (i and x.previous_digest!=chain[i-1].receipt_digest) or
                       (i and x.observed_at<chain[i-1].observed_at) or
                       x.observed_at>int(time.time()) for i,x in enumerate(chain)):
                    raise ValueError("chain")
                if read_adapter_route(folder,model)!=route:raise ValueError("route changed")
                from dataclasses import asdict
                result["binding"]=asdict(binding)
                result["receipts"]=[{"receipt":asdict(x),"receipt_digest":x.receipt_digest} for x in chain]
                if isinstance(self.driver,ExistingContainerDriver) and self.driver.running(self.specs[model]):
                    self.driver.verify_adapter_route(self.specs[model],folder)
                    if read_adapter_route(folder,model)!=route:raise ValueError("route changed")
                    result["live_status"]="LOADED_READBACK_PASS"
                    result["weight_identity"]={"binding_digest":binding.binding_digest,"gguf_sha256":route["gguf_sha256"],
                                               "base_gguf_sha256":route["base_gguf_sha256"],
                                               "promotion_receipt_digest":promoted.receipt_digest}
                else:result["live_status"]="NOT_RESIDENT"
                result["observed_at"]=int(time.time())
                return result
            except AdmissionError:raise
            except (OSError,ValueError,TypeError,KeyError,ImportError) as exc:
                raise AdmissionError(503,"ADAPTER_RECEIPT_READBACK_INVALID") from exc

    def training_status(self, model=None):
        """Readback only. Not a writer lease or an authorization grant."""
        with self.lock:
            if self.resource_folder is None or self.resource_instance is None:
                raise AdmissionError(503, 'TRAINING_RESOURCE_NOT_INITIALIZED')
            try:
                st = os.stat(self.resource_folder / 'model-resource-v1.lock', follow_symlinks=False)
                if (not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid() or
                st.st_mode & 0o077 or st.st_nlink != 1):
                    raise ValueError('INVALID_LOCK')
            except (OSError, ValueError) as error:
                raise AdmissionError(503, 'MODEL_RESOURCE_LOCK_INVALID') from error
            result = {'schema': 1, 'instance': self.resource_instance,
                      'source_sha256': self.resource_source,
                      'lock_device': st.st_dev, 'lock_inode': st.st_ino,
                      'active': dict(self.active), 'handoff': self.handoff is not None,
                      'pending': sorted(self.orphaned), 'transitioning': sorted(self.transitioning),
                      'queued': len(self.waiters),
                      'queued_by_model': {m:sum(self.waiter_models.get(t)==m for t in self.waiters)
                                          for m in self.specs}}
        result['resident'] = sorted(self.running())
        try:
            if __package__:
                from .training_control import writer_status
            else:
                from training_control import writer_status
            result['writer'] = writer_status(self.resource_folder)
            result["coexecution_model"] = None
            w = result["writer"]
            ready = scoped_training_locks_ready(self.resource_folder)
            if self.scoped_training and not ready:
                raise AdmissionError(503, "TRAINING_RESOURCE_SCOPE_INCOMPLETE")
            if ready and w["kernel_lock"] == "EXCLUSIVE_HELD":
                target = w["record"]["model"] if w["state"]=="ACTIVE" and w["record"] else model
                other = next((m for m in self.specs if m != target), None) if target in self.specs else None
                if other and (result["active"][other] or other in result["resident"]
                              or other in result["transitioning"] or other in result["pending"]):
                    self._verify_training_coexecution(other, cold=False)
                    result["coexecution_model"] = other
        except Exception as error:
            # A failed or corrupt writer readback never implies an empty lease.
            raise AdmissionError(503,'TRAINING_WRITER_READBACK_UNAVAILABLE') from error
        return result

    def _configure_recovery(self, folder):
        """Journal leases in the existing Gate volume; fail closed on corruption."""
        with self.lock:
            path = Path(folder) / 'active-leases.json'
            if path.is_file():
                try:
                    content = json.loads(path.read_text(encoding='utf-8'))
                    counts = content['active']
                    if (content.get('schema') != 1 or
                            set(counts) != set(self.specs) or
                            any(type(v) is not int or v < 0
                                for v in counts.values())):
                        raise ValueError('INVALID_JOURNAL')
                except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                    raise AdmissionError(503, 'LEASE_JOURNAL_CORRUPT') from error
                self.orphaned = {m for m, count in counts.items() if count > 0}
            self._load_handoff(folder)
            self.lease_journal = path
            self._persist_leases()

    def _backend_slots_idle(self, model):
        spec = self.specs[model]
        try:
            connection = backend_http_connection(spec, timeout=3)
            try:
                connection.request('GET', '/slots')
                response = connection.getresponse()
                if response.status != 200:
                    return False
                validate_native_generation_framing(response)
                raw = response.read(65537)
                declared = response.getheader('Content-Length',None)
                # An idle-looking JSON prefix is not an independent slot
                # observation if bounded HTTP framing is incomplete.
                if len(raw)>65536 or (declared is not None and int(declared)!=len(raw)):
                    return False
                records = strict_provider_json(raw.decode('utf-8'))
                return (isinstance(records, list) and len(records) > 0 and
                        all(isinstance(slot, dict) and
                            type(slot.get('is_processing')) is bool and
                            not slot['is_processing'] for slot in records))
            finally:
                connection.close()
        except (AdmissionError, OSError, ValueError, TypeError, TimeoutError, UpstreamHTTPException):
            return False

    def recover_orphans(self):
        with self._resource_guard():
            return self._recover_orphans()

    def _recover_orphans(self):
        # Do not infer idle status from /health. Require two independent
        # /slots observations; lack of a supported slots API fails closed.
        with self.lock:
            candidates = [m for m in self.orphaned if not self.active[m]]
        for model in candidates:
            running = self.driver.running(self.specs[model])
            idle = not running or self._backend_slots_idle(model)
            with self.lock:
                if model not in self.orphaned or self.active[model]:
                    continue
                self.orphan_idle_samples[model] = (
                    self.orphan_idle_samples.get(model, 0) + 1 if idle else 0)
                if not running or self.orphan_idle_samples[model] >= 2:
                    # Never release an orphan reservation in memory before
                    # its durable journal update succeeds. A failed fsync or
                    # rename must leave global capacity protected.
                    old_samples = self.orphan_idle_samples.pop(model, None)
                    self.orphaned.remove(model)
                    try:
                        self._persist_leases()
                    except BaseException:
                        self.orphaned.add(model)
                        if old_samples is not None:
                            self.orphan_idle_samples[model] = old_samples
                        raise
                    self.wait_condition.notify_all()

    def running(self):
        return {name for name,spec in self.specs.items() if self.driver.running(spec)}

    def preflight(self):
        # Startup inspection is not a model effect; a reserved dispatch must
        # not prevent Gate status from becoming available after a restart.
        guard = (contextlib.nullcontext() if self.resource_folder is None
                 else model_resource_lock(self.resource_folder))
        with guard:
            return self._preflight()

    def _preflight(self):
        """Reject over-capacity inherited residents; never evict them on startup."""
        with self.lock:
            loaded = self.running()
            if len(loaded) > self.max_loaded:
                if self.lease_journal is None or len(loaded) > 3:
                    raise AdmissionError(409, 'EXISTING_RESIDENCY_EXCEEDS_POLICY')
                self.orphaned.update(loaded)
                self._persist_leases()
            # Inherited ready residents must enter the same idle TTL policy
            # as models first loaded by this coordinator.
            started = self.clock()
            for name in loaded:
                if self.used[name] is None:
                    self.used[name] = started
            return loaded

    def _make_room(self, target):
        loaded = self.running()
        if self.handoff is not None:
            raise AdmissionError(429, 'HANDOFF_IN_PROGRESS')
        evicted = []
        if target in loaded:
            return evicted
        while len(loaded) >= self.max_loaded:
            idle = [m for m in loaded if self.active[m] == 0 and m != target and m not in self.orphaned
                    and not (self.parent_cpu_shared and self.restore_warm and self.specs[m]['warm'])]
            if not idle:
                raise AdmissionError(429, 'ALL_RESIDENT_MODELS_LEASED')
            victim = min(idle,key=lambda m:(self.specs[m]['warm'],self.used[m] or 0,m))
            # The cold target is reserved by acquire(). Reserve the victim too:
            # unrelated ready-model leases must not wait on a slow Docker stop.
            self.transitioning.add(victim)
            try:
                self.lock.release()
                try:
                    self.driver.stop(self.specs[victim])
                    if self.driver.running(self.specs[victim]):
                        raise AdmissionError(503, 'EVICTION_NOT_CONFIRMED')
                finally:
                    self.lock.acquire()
            finally:
                self.transitioning.discard(victim)
            evicted.append(victim)
            loaded.remove(victim)
        return evicted

    def _restore_previous(self, target, previous):
        # Called only while holding self.lock. Roll back even when Docker
        # stopped a resident before returning its stop acknowledgment.
        spec = self.specs[target]
        if self.driver.running(spec):
            self.driver.stop(spec)
        for old in previous:
            if not self.driver.running(self.specs[old]):
                self.driver.start(self.specs[old])
            if not self.driver.running(self.specs[old]):
                raise AdmissionError(503, 'ROLLBACK_RESIDENT_NOT_RUNNING')

    def acquire(self, model, *, resident_only=False):
        guard = self._resource_guard(model)
        guard.__enter__()
        try:
            acquired = self._acquire(model,resident_only=True) if resident_only else self._acquire(model)
            with self.lock:
                self.resource_leases[acquired] = guard
            return acquired
        except BaseException:
            guard.__exit__(None, None, None)
            raise

    def _assert_personal_resource_admission(self, model, *, own_transition=False):
        # Existing Coordinator lock must be held. Keep all lifecycle,
        # semaphore, journal and queue effects with this same owner.
        if not self.personal_model_resource_profile:
            return
        if __package__:
            from .personal_inference_profile import personal_lease_conflict
        else:
            from personal_inference_profile import personal_lease_conflict
        transitioning = self.transitioning - ({model} if own_transition else set())
        code = personal_lease_conflict(model,
            (name for name, active in self.active.items() if active),
            self.orphaned, transitioning, small_model_limit=self.small_model_benchmark_max_requests or 2)
        if code is not None:
            raise AdmissionError(429, code)

    def _acquire(self, model, *, warm_only=False, resident_only=False):
        if model not in self.specs:
            raise AdmissionError(404, 'UNKNOWN_MODEL')
        if self.resource_folder is not None:
            read_adapter_route(self.resource_folder,model)
        spec = self.specs[model]
        previous = None
        semaphore_acquired = False
        with self.lock:
            if resident_only:
                # Qualification is fail-fast and atomic with the existing
                # resource/Coordinator lease. Do not wait behind or join work.
                if warm_only or self.waiters or self.waiter_inflight or self.transitioning or self.handoff is not None or self.orphaned or any(self.active.values()):
                    raise AdmissionError(429,'RESIDENT_ONLY_STATE_BUSY_OR_UNKNOWN')
            if warm_only and (self.waiters or self.transitioning or self.handoff
                    or model in self.running() or len(self.running())>=self.max_loaded):
                raise AdmissionError(429,"WARM_RESTORE_DEFERRED")
            if model in self.orphaned:
                raise AdmissionError(503, 'ORPHANED_LEASE_RECOVERY_PENDING')
            if self.active[model]:
                raise AdmissionError(429, 'MODEL_CONCURRENCY_LIMIT')
            # After Gate restart, an orphaned backend may still be executing
            # a detached inference. Its unknown lease reserves one GLOBAL
            # inference slot until /slots proves that model idle. The local
            # semaphore alone only knows leases acquired by this process.
            if sum(self.active.values()) + len(self.orphaned) >= self.max_active:
                raise AdmissionError(429, 'GLOBAL_CONCURRENCY_LIMIT')
            if model in self.transitioning:
                raise AdmissionError(429, 'MODEL_TRANSITION_BUSY')
            self._assert_personal_resource_admission(model)
            # Only this warm admission check differs from residency.
            # Keep the existing resource/Coordinator lock, and fail before
            # taking a lease, persisting, or entering the generation handler.
            admission_running = getattr(self.driver, 'running_for_admission', None)
            if callable(admission_running):
                warm_running = admission_running(spec)
            else:
                warm_running = self.driver.running(spec)
                if warm_running:
                    healthy=self.driver.healthy(spec)
                    if not healthy or (resident_only and healthy is not True):
                        raise AdmissionError(503, 'BACKEND_HEALTH_UNVERIFIED')
            if resident_only:
                if warm_running is not True:
                    raise AdmissionError(503,'RESIDENT_ONLY_MODEL_NOT_READY')
                # Positive backend /slots observation in the same gate admission
                # boundary. Direct-client/host lifecycle exclusion is external.
                if not self._backend_slots_idle(model):
                    raise AdmissionError(503,'RESIDENT_ONLY_SLOTS_UNVERIFIED')
            if warm_running:
                if not self.semaphore.acquire(blocking=False):
                    raise AdmissionError(429, 'GLOBAL_CONCURRENCY_LIMIT')
                self.active[model] += 1
                self.used[model] = self.clock()
                try:
                    self._persist_leases()
                except AdmissionError:
                    self.active[model] -= 1
                    self.semaphore.release()
                    raise
                return model
            if self.transitioning or self.handoff is not None:
                raise AdmissionError(429, 'MODEL_TRANSITION_BUSY')
            # Avoid a pointless cold start when every inference slot is
            # already leased; no slot is held while the model actually loads.
            if sum(self.active.values()) >= self.max_active:
                raise AdmissionError(429, 'GLOBAL_CONCURRENCY_LIMIT')
            # A cold-load reservation is not an active inference lease.
            # Do not occupy the global inference slots during Docker startup.
            previous = self.running()
            self.transitioning.add(model)
        lifecycle_started = False
        try:
            # The current Contabo owner has a fixed four-model cap sum, but
            # parent memory.current also includes non-lane usage and cache.
            # Reserve the existing cold transition, then fail before any
            # Docker start/eviction if the target's full startup ceiling
            # cannot fit the same live headroom contract as handoff.
            # Existing READY leases do not enter this cold path.
            if self.parent_cpu_shared and self.shared_parent_profile in CONTABO_PARENT_PROFILES:
                self._verify_cold_start_budget(model)
            lifecycle_started = True
            with self.lock:
                self._make_room(model)
            self.driver.start(spec)
            deadline = self.clock() + self.start_timeout
            while self.clock() < deadline:
                if self.driver.healthy(spec):
                    # A listening private HTTP endpoint does not prove Docker
                    # has completed its configured healthcheck. A cold
                    # token preflight must not release a lease before the
                    # same subsequent warm-admission predicate is true.
                    if not callable(admission_running):
                        break
                    try:
                        if admission_running(spec) is True:
                            break
                    except AdmissionError as exc:
                        if exc.code != 'BACKEND_HEALTH_STARTING':
                            raise
                time.sleep(0.4)
            else:
                raise AdmissionError(503, 'MODEL_START_TIMEOUT')
            with self.lock:
                self._assert_personal_resource_admission(model, own_transition=True)
                if not self.semaphore.acquire(blocking=False):
                    raise AdmissionError(429, 'GLOBAL_CONCURRENCY_LIMIT')
                semaphore_acquired = True
                self.active[model] += 1
                self.used[model] = self.clock()
                try:
                    self._persist_leases()
                except AdmissionError:
                    self.active[model] -= 1
                    raise
            return model
        except BaseException:
            if semaphore_acquired:
                self.semaphore.release()
            # Budget refusal preceded all lifecycle effects. Do not invoke
            # compensating Docker operations for an untouched cold target.
            if lifecycle_started:
                with self.lock:
                    try:
                        self._restore_previous(model, previous)
                    except Exception as error:
                        raise AdmissionError(503, 'MODEL_START_ROLLBACK_FAILED') from error
            raise
        finally:
            with self.lock:
                self.transitioning.discard(model)

    def reserve_uncertain_generation(self, model):
        """Keep the existing slot reservation after ambiguous native transport.

        Called inside the active lease, before releasing it. Its already
        durable active journal count protects a crash before release. The
        ordinary release persists the same reservation as an orphan instead
        of advertising an idle slot. Only existing /slots recovery clears it.
        """
        with self.lock:
            if self.active.get(model, 0) != 1:
                raise RuntimeError('UNKNOWN_GENERATION_WITHOUT_LEASE')
            self.orphaned.add(model)
            self.orphan_idle_samples.pop(model, None)

    def release(self, model):
        with self.lock:
            if self.active[model] <= 0:
                raise RuntimeError('DOUBLE_RELEASE')
            guard = self.resource_leases.pop(model, None)
            try:
                return self._release(model)
            finally:
                if guard is not None:
                    guard.__exit__(None, None, None)

    def _release(self, model):
        # Keep the model lease count and global inference slot in sync.
        # Releasing outside the lock briefly exposed an idle model while the
        # global slot was still unavailable to the next request.
        with self.lock:
            if self.active[model] <= 0:
                raise RuntimeError('DOUBLE_RELEASE')
            self.active[model] -= 1
            self.used[model] = self.clock()
            try:
                self._persist_leases()
            finally:
                self.semaphore.release()
                self.wait_condition.notify_all()

    def _admission_now(self):
        # Monotonic-anchored time cannot make an expired ID fresh after a
        # backwards wall-clock adjustment. The epoch changes at restart.
        return int(self.admission_epoch_wall + max(0, self.clock() - self.admission_epoch_clock))

    def admission_cancel_challenge(self):
        with self.wait_condition:
            return {'schema': ADMISSION_CANCEL_SCHEMA, 'epoch': self.admission_epoch,
                    'issued_at': self._admission_now(), 'issue_seconds': ADMISSION_ISSUE_SECONDS,
                    'future_seconds': ADMISSION_FUTURE_SECONDS}

    def _prune_admissions(self, now):
        # Terminal IDs are retained until they cannot be registered again.
        # Active requests never expire or release a lease through this map.
        for key, attempt in list(self.admission_attempts.items()):
            if attempt['terminal'] and now > attempt['issued_at'] + ADMISSION_ISSUE_SECONDS:
                del self.admission_attempts[key]

    def _admission_id(self, request_id):
        if not isinstance(request_id, str):
            raise AdmissionError(422, 'INVALID_ADMISSION_ID')
        match = re.fullmatch(r'([a-f0-9]{32}):([0-9]{1,12}):([a-f0-9]{32})', request_id)
        if not match or match[1] != self.admission_epoch:
            raise AdmissionError(422, 'INVALID_ADMISSION_ID')
        return int(match[2])

    @staticmethod
    def _admission_capability_digest(capability):
        if not isinstance(capability, str) or not re.fullmatch(r'[a-f0-9]{64}', capability):
            raise AdmissionError(422, 'INVALID_ADMISSION_CAPABILITY')
        # The caller owns CSPRNG generation; length alone is not entropy proof.
        return hashlib.sha256(capability.encode('ascii')).digest()

    def register_admission(self, model, client, request_id=None, capability=None, *, transport_lost=None, dispatch_kind='GENERATION_POST'):
        """Register exact one request before its existing admission/lease."""
        attempt = {'cancelled': False, 'dispatch_started': False, 'terminal': False,
                   'transport_lost': transport_lost, 'model': model, 'client': client,
                   'dispatch_kind': dispatch_kind, 'cancel_reason': None}
        if request_id is None and capability is None:
            return attempt  # no public ID; still check confirmed hard errors
        issued = self._admission_id(request_id)
        digest = self._admission_capability_digest(capability)
        if not isinstance(client, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._:-]{0,63}', client):
            raise AdmissionError(422, 'INVALID_CLIENT_LABEL')
        with self.wait_condition:
            now = self._admission_now()
            self._prune_admissions(now)
            if not now - ADMISSION_ISSUE_SECONDS <= issued <= now + ADMISSION_FUTURE_SECONDS:
                raise AdmissionError(422, 'ADMISSION_ID_EXPIRED')
            if request_id in self.admission_attempts:
                raise AdmissionError(409, 'ADMISSION_ID_ALREADY_USED')
            if any(hmac.compare_digest(old['capability_digest'], digest)
                   for old in self.admission_attempts.values()):
                raise AdmissionError(409, 'ADMISSION_CAPABILITY_ALREADY_USED')
            if len(self.admission_attempts) >= ADMISSION_TRACK_LIMIT:
                raise AdmissionError(429, 'ADMISSION_TRACKING_FULL')
            attempt.update(issued_at=issued, capability_digest=digest)
            self.admission_attempts[request_id] = attempt
        return attempt

    def cancel_admission(self, model, client, request_id, capability):
        # Existing Gate bearer authentication precedes this method. The label
        # alone is never authority: an independent secret capability and exact
        # model/client/request binding are required. Do not expose IDs or hashes.
        self._admission_id(request_id)
        digest = self._admission_capability_digest(capability)
        with self.wait_condition:
            self._prune_admissions(self._admission_now())
            attempt = self.admission_attempts.get(request_id)
            if (attempt is None or attempt['model'] != model or attempt['client'] != client
                    or not hmac.compare_digest(attempt['capability_digest'], digest)):
                raise AdmissionError(404, 'ADMISSION_REQUEST_NOT_FOUND')
            if attempt['dispatch_started']:
                # Never assert cancel, lease release or backend idleness after
                # dispatch intent crossed the atomic point of no return.
                raise AdmissionError(409, 'ADMISSION_DISPATCH_STARTED')
            if attempt['terminal']:
                if attempt['cancelled']:
                    # A lost cancel receipt can be queried with the same
                    # capability, without replaying generation or asserting
                    # physical idleness/lease release.
                    return {'schema': ADMISSION_CANCEL_SCHEMA, 'status': 'CANCELLATION_CONFIRMED_NOT_STARTED',
                            'dispatch_kind': attempt['dispatch_kind'], 'dispatch_status': 'NOT_STARTED',
                            'lease_release': 'NOT_ATTESTED'}
                raise AdmissionError(409, 'ADMISSION_REQUEST_TERMINAL')
            attempt['cancelled'] = True
            if attempt['cancel_reason'] is None:
                attempt['cancel_reason'] = 'EXPLICIT_CANCEL'
            self.wait_condition.notify_all()
            return {'schema': ADMISSION_CANCEL_SCHEMA, 'status': 'CANCELLATION_ADMITTED',
                    'dispatch_kind': attempt['dispatch_kind'], 'dispatch_status': 'NOT_STARTED',
                    'lease_release': 'PENDING'}

    def _check_admission_locked(self, attempt):
        if attempt is None or attempt['dispatch_started']:
            return
        lost = attempt.get('transport_lost')
        if callable(lost) and lost():
            attempt['cancelled'] = True
            if attempt['cancel_reason'] is None:
                attempt['cancel_reason'] = 'CONFIRMED_TRANSPORT_LOST'
        if attempt['cancelled']:
            raise AdmissionError(409, 'ADMISSION_CANCELLED_BEFORE_DISPATCH')

    def check_admission(self, attempt):
        with self.wait_condition:
            self._check_admission_locked(attempt)

    def begin_admission_dispatch(self, attempt):
        # Same lock as cancel_admission. A cancellation accepted before this
        # mark guarantees zero backend dispatch. After the mark, outcome may
        # be unknown; existing transport/lease recovery remains authoritative.
        with self.wait_condition:
            self._check_admission_locked(attempt)
            if attempt is not None:
                attempt['dispatch_started'] = True

    def finish_admission(self, attempt):
        if attempt is not None:
            with self.wait_condition:
                attempt['terminal'] = True
                attempt['transport_lost'] = None
                self._prune_admissions(self._admission_now())
                self.wait_condition.notify_all()

    def _next_waiter(self, model=None):
        # Preserve arrival order within a client while preventing a single
        # busy client from always winning the next shared inference slot.
        # Client labels are advisory; authentication remains the API key.
        if not self.waiters:
            return None
        scoped = self.scoped_training and model in self.specs
        available = [ticket for ticket in self.waiters
                     if ticket not in self.waiter_inflight and
                     not (self.waiter_admissions.get(ticket) or {}).get('cancelled', False) and
                     (not scoped or self.waiter_models.get(ticket)==model)]
        # Rotate over DISTINCT active callers, not merely "different from the
        # last caller". The latter alternates A/B forever while C waits
        # behind a long backlog, violating the no-starvation requirement.
        first_ticket = {}
        order = []
        for ticket in available:
            client = self.waiter_clients.get(ticket, 'default')
            if client not in first_ticket:
                first_ticket[client] = ticket
                order.append(client)
        if not order:
            return None
        last = self.last_served_model_client[model] if scoped else self.last_served_client
        turn = (order.index(last) + 1 if last in first_ticket else 0)
        return first_ticket[order[turn % len(order)]]

    def acquire_wait(self, model, wait_seconds=0, client='default', *, resident_only=False, admission=None):
        # Explicit opt-in, bounded FIFO within each client; no active slot is reserved while
        # requests wait, and slow Docker transitions run outside the queue lock.
        if type(wait_seconds) not in (int, float) or not 0 <= wait_seconds <= 30:
            raise AdmissionError(422, 'INVALID_WAIT_DEADLINE')
        if not isinstance(client, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._:-]{0,63}', client):
            raise AdmissionError(422, 'INVALID_CLIENT_LABEL')
        if resident_only and wait_seconds:
            raise AdmissionError(422,'RESIDENT_ONLY_WAIT_FORBIDDEN')
        self.check_admission(admission)
        if not wait_seconds:
            # Fail-fast traffic cannot jump ahead of clients that elected to
            # wait. Keep admission FIFO across both request classes.
            with self.wait_condition:
                # A dispatched cold loader is no longer queued for an
                # inference slot. READY fail-fast calls must not be blocked
                # by it, while undispatched waiting callers retain priority.
                if self._next_waiter(model) is not None:
                    raise AdmissionError(429, 'ADMISSION_QUEUE_BUSY')
            acquired = self.acquire(model,resident_only=True) if resident_only else self.acquire(model)
            try:
                self.check_admission(admission)
            except AdmissionError:
                self.release(model)
                raise
            return acquired
        if model not in self.specs:
            raise AdmissionError(404, 'UNKNOWN_MODEL')
        deadline = self.clock() + wait_seconds
        ticket = object()
        # Queue registration does not load or execute a model. A scoped
        # trainer may own the target lock while a caller waits for its next
        # committed boundary. Keep the common lifecycle fence here; acquire()
        # still obtains and validates the real model lease before inference.
        # Legacy/unscoped configurations retain their original fence.
        registration=(model_resource_lock(self.resource_folder)
                      if self.scoped_training and self.resource_folder is not None
                      and scoped_training_locks_ready(self.resource_folder)
                      else self._resource_guard(model))
        with registration:
            with self.wait_condition:
                if len(self.waiters) >= 64:
                    raise AdmissionError(429, 'ADMISSION_QUEUE_FULL')
                self._check_admission_locked(admission)
                self.waiters.append(ticket)
                self.waiter_clients[ticket] = client
                self.waiter_models[ticket] = model
                self.waiter_admissions[ticket] = admission
        try:
            while True:
                with self.wait_condition:
                    self._check_admission_locked(admission)
                    remaining = deadline - self.clock()
                    if remaining <= 0:
                        raise AdmissionError(429, 'ADMISSION_DEADLINE_EXPIRED')
                    if self._next_waiter(model) is not ticket:
                        self.wait_condition.wait(timeout=min(remaining, 0.25))
                        continue
                    # Mark this candidate dispatched before any potentially
                    # slow Docker load. Other queued READY requests may use
                    # a separate idle slot while this one is in progress.
                    self.waiter_inflight.add(ticket)
                # The Coordinator's own lock must remain independently
                # releasable throughout cold start, eviction and readiness.
                try:
                    acquired = self.acquire(model)
                    try:
                        self.check_admission(admission)
                    except AdmissionError:
                        # Do not stop a newly warm model or another owner's
                        # lease: release only this request's acquired slot.
                        self.release(model)
                        raise
                    # A cold Docker load may complete after the caller's
                    # deadline. Never return an already-expired inference
                    # lease, and always release the reserved global slot.
                    if self.clock() >= deadline:
                        self.release(model)
                        raise AdmissionError(429, 'ADMISSION_DEADLINE_EXPIRED')
                    with self.wait_condition:
                        self.last_served_client = client
                        self.last_served_model_client[model] = client
                        self.waiter_inflight.discard(ticket)
                        self.wait_condition.notify_all()
                    return acquired
                except AdmissionError as error:
                    if error.code == 'ADMISSION_DEADLINE_EXPIRED':
                        raise
                    if error.status != 429:
                        raise
                with self.wait_condition:
                    self.waiter_inflight.discard(ticket)
                    self.wait_condition.notify_all()
                    remaining = deadline - self.clock()
                    if remaining > 0:
                        self.wait_condition.wait(timeout=min(remaining, 0.25))
        finally:
            with self.wait_condition:
                self.waiter_inflight.discard(ticket)
                self.waiters.remove(ticket)
                self.waiter_clients.pop(ticket, None)
                self.waiter_models.pop(ticket, None)
                self.waiter_admissions.pop(ticket, None)
                self.wait_condition.notify_all()

    @contextlib.contextmanager
    def lease(self, model, wait_seconds=0, client='default', inference_identity=None, *, resident_only=False, admission=None):
        capture_owner=getattr(self.driver,'capture_context_owner_admission',None)
        manager=(capture_owner(self.specs[model]) if model in INFERENCE_SUPPORT_MODELS and model in self.specs and callable(capture_owner) else contextlib.nullcontext(None))
        with manager as capture:
            opts = {'admission': admission} if admission is not None else {}
            if resident_only:
                self.acquire_wait(model,wait_seconds,client=client,resident_only=True,**opts)
            else:
                self.acquire_wait(model, wait_seconds, client=client,**opts)
            try:
                route = None
                if self.resource_folder is not None and isinstance(self.driver,ExistingContainerDriver):
                    route = self.driver.verify_adapter_route(self.specs[model],self.resource_folder)
                if inference_identity is not None and model in ('qwen35','coder'):
                    # Identity is captured from the backend verified under this
                    # inference lease, never from a separate status request.
                    inference_identity.update({'schema':'gace.ai-core.inference-weight/v1',
                        'gate_model':model,'model_id':self.specs[model]['model_id'],
                        'status':'NOT_VERIFIED'})
                    if route is not None:
                        boot = self.driver.adapter_boots.get(model)
                        if not boot or boot[-1] != route['gguf_sha256']:
                            raise AdmissionError(503,'ADAPTER_RUNTIME_IDENTITY_UNAVAILABLE')
                        inference_identity.update({'status':'PROMOTED_VERIFIED',
                            'binding_digest':route['binding_digest'],
                            'gguf_sha256':route['gguf_sha256'],
                            'base_gguf_sha256':route['base_gguf_sha256'],
                            'promotion_receipt_digest':route['promotion_receipt_digest'],
                            'backend_instance_sha256':hashlib.sha256(json.dumps(boot[:2],separators=(',',':')).encode()).hexdigest()})
                self.check_admission(admission)
                spec = self.specs[model]
                context_reader = getattr(self.driver,'context_owner_observation',None)
                if capture is not None:
                    if not callable(context_reader):
                        raise AdmissionError(503,'BACKEND_CONTEXT_OWNER_ADMISSION_UNVERIFIED')
                    # Per-lease copy: never modify the shared startup spec or
                    # borrow a capacity observation from another model.
                    spec = {**spec,'_context_owner_observation':context_reader(spec,capture)}
                yield spec
            finally:
                self.release(model)

    def _read_parent_budget(self):
        # Parent CPU quota governs active inference, not the number of
        # idle-but-resident models during a short handoff.
        return verify_parent_budget(
            self.specs, {'max_resident': self.max_loaded if self.parent_cpu_shared else self.max_active,
                         **({'max_active': self.max_active,'parent_cpu_shared':True,
                             'personal_model_resource_profile':self.personal_model_resource_profile,
                             'shared_parent_profile':self.shared_parent_profile,
                             **({'small_model_benchmark_max_requests':self.small_model_benchmark_max_requests}
                                if self.small_model_benchmark_max_requests is not None else {})}
                            if self.parent_cpu_shared else {})})

    def _verify_handoff_budget(self):
        budget = self._read_parent_budget()
        projected = sum(sorted(
            (item['memory_limit_bytes'] for item in self.specs.values()),
            reverse=True)[:max(3,self.max_loaded) if self.parent_cpu_shared else 3])
        if projected > budget['parent_memory_max']:
            raise AdmissionError(409, 'HANDOFF_MEMORY_CEILING_EXCEEDED')
        # Preserve the established conservative largest-lane handoff check.
        largest = max(item['memory_limit_bytes'] for item in self.specs.values())
        live = self._verify_live_start_headroom(budget, largest, 'HANDOFF')
        return {**budget, 'selected_memory_ceiling': projected, **live}

    def _verify_cold_start_budget(self, model):
        # An ordinary cold load knows its exact registered target. Charging the
        # largest unrelated model would reject a lawful smaller-model start.
        budget = self._read_parent_budget()
        live = self._verify_live_start_headroom(
            budget, self.specs[model]['memory_limit_bytes'], 'COLD_START')
        return {**budget, **live}

    def _verify_live_start_headroom(self, budget, starting_ceiling, purpose):
        """Existing conservative live headroom rule, shared by cold/handoff.

        This is a bounded observation, not a guarantee of future allocation
        or an alternative to the static owner caps and parent kernel limits.
        """
        if purpose not in ('HANDOFF', 'COLD_START') or type(starting_ceiling) is not int or starting_ceiling <= 0:
            raise ValueError('INVALID_LIVE_START_BUDGET')
        try:
            current = int((parent_cgroup_folder() / 'memory.current')
                          .read_text().strip())
            if current < 0:
                raise ValueError('INVALID_MEMORY_CURRENT')
        except (OSError, ValueError) as error:
            raise AdmissionError(503, purpose + '_MEMORY_CURRENT_UNAVAILABLE') from error
        # A newly started backend can use its entire registered container
        # ceiling while loading. Keep the existing 1 GiB below High.
        projected_live = current + starting_ceiling + 1024**3
        cache_allowance = 0
        if projected_live > budget['parent_memory_high']:
            try:
                stats = {}
                required = {'file', 'file_mapped', 'file_dirty',
                            'file_writeback', 'shmem'}
                for line in (parent_cgroup_folder() / 'memory.stat').read_text().splitlines():
                    fields = line.split()
                    if len(fields) == 2 and fields[0] in required:
                        stats[fields[0]] = int(fields[1])
                if (set(stats) != required or any(v < 0 for v in stats.values())):
                    raise ValueError('INVALID_MEMORY_STAT')
            except (OSError, ValueError) as error:
                raise AdmissionError(503, purpose + '_MEMORY_STAT_UNAVAILABLE') from error
            # Keep the existing rule: only half the estimated clean unmapped
            # file cache is reclaimable; mapped/dirty/writeback/shmem is not.
            clean_unmapped = max(
                0, stats['file'] - stats['file_mapped']
                   - stats['file_dirty'] - stats['file_writeback']
                   - stats['shmem'])
            cache_allowance = clean_unmapped // 2
            if projected_live - cache_allowance > budget['parent_memory_high']:
                raise AdmissionError(429, purpose + '_INSUFFICIENT_LIVE_HEADROOM')
        return {'parent_memory_current': current,
                'estimated_clean_cache_allowance': cache_allowance}

    def handoff_begin(self, previous, target, owner, ttl=120):
        with self._resource_guard():
            return self._handoff_begin(previous, target, owner, ttl)

    def _handoff_begin(self, previous, target, owner, ttl=120):
        """Reserve one temporary third resident; no HTTP/public API implied.

        The existing ready model remains usable. A handoff reservation is
        explicitly owner-bound and short-lived; a second transition is denied.
        """
        # Personal DASD has no speculative handoff/pre-warm route. Its only
        # model activation is the existing admitted direct advisory/owner probe.
        if self.personal_model_resource_profile and 'dasd4b' in (previous,target):
            raise AdmissionError(403,'DASD_ON_DEMAND_ADVISORY_REQUIRED')
        if previous not in self.specs or target not in self.specs or previous == target:
            raise AdmissionError(422, 'INVALID_HANDOFF_MODELS')
        if not isinstance(owner, str) or not owner or len(owner) > 128:
            raise AdmissionError(422, 'INVALID_HANDOFF_OWNER')
        if isinstance(ttl, bool) or not isinstance(ttl, (int, float)) or not 1 <= ttl <= 600:
            raise AdmissionError(422, 'INVALID_HANDOFF_TTL')
        with self.lock:
            if self.handoff or self.transitioning:
                raise AdmissionError(429, 'HANDOFF_IN_PROGRESS')
            # A third resident may be started only after every old inference
            # from an interrupted Gate process has been reconciled. An orphan
            # unrelated to `previous` and `target` is still a live resource.
            if self.orphaned:
                raise AdmissionError(503, 'ORPHANED_LEASE_RECOVERY_PENDING')
            loaded = self.running()
            if len(loaded) > self.max_loaded:
                raise AdmissionError(409, 'HANDOFF_RESIDENCY_NOT_READY')
            needs_start = target not in loaded
            if needs_start:
                self._assert_personal_resource_admission(target)
            if len(loaded) + int(needs_start) > 3:
                raise AdmissionError(409, 'HANDOFF_CAPACITY_EXCEEDED')
            # Reserve under the mutex; the potentially slow parent cgroup
            # probe happens after unlocking so ready inference can proceed.
            self.handoff = {'from': previous, 'to': target, 'owner': owner,
                            'ticket': secrets.token_urlsafe(32),
                            'expires': None, 'ready_ttl': ttl,
                             'started_target': needs_start,
                             'final_action': None}
            # Reserve durably before any third-model physical startup.
            try:
                self._persist_handoff()
            except BaseException:
                self.handoff = None
                raise
            if needs_start:
                self.transitioning.add(target)
        try:
            budget = self.handoff_budget_check() if needs_start else None
            if needs_start:
                if budget['selected_memory_ceiling'] <= 0 or budget['selected_cpu_ceiling'] <= 0:
                    raise AdmissionError(409, 'HANDOFF_PARENT_BUDGET_INVALID')
                self.driver.start(self.specs[target])
                deadline = self.clock() + self.start_timeout
                while self.clock() < deadline:
                    if self.driver.healthy(self.specs[target]):
                        break
                    time.sleep(0.4)
                else:
                    raise AdmissionError(503, 'HANDOFF_TARGET_NOT_READY')
            with self.lock:
                if len(self.running()) > 3:
                    raise AdmissionError(503, 'HANDOFF_CAPACITY_EXCEEDED')
                self.handoff['expires'] = self.clock() + self.handoff.pop('ready_ttl')
                self._persist_handoff()
                # A handoff-only third model has never acquired an inference
                # lease. Without this timestamp it stays resident forever:
                # the idle reaper deliberately ignores None last-use values.
                if needs_start:
                    self.used[target] = self.clock()
                elif self.used[target] is None:
                    self.used[target] = self.clock()
                return dict(self.handoff)
        except BaseException:
            # A failed start can already have made the target resident.
            # Never forget its reservation until its shutdown is confirmed:
            # otherwise a later cold start could create a fourth resident.
            cleanup_ok = False
            try:
                if needs_start and self.driver.running(self.specs[target]):
                    self.driver.stop(self.specs[target])
                cleanup_ok = not needs_start or not self.driver.running(self.specs[target])
            except Exception:
                pass
            with self.lock:
                if cleanup_ok:
                    old = self.handoff
                    self.handoff = None
                    try:
                        self._persist_handoff()
                    except BaseException:
                        self.handoff = old
                        raise
                else:
                    # Retain the abort intent until the third-model stop
                    # succeeds, even when the Gate process restarts.
                    self.handoff['expires'] = self.clock()
                    self.handoff['final_action'] = 'abort'
                    self._persist_handoff()
            if not cleanup_ok:
                raise AdmissionError(503, 'HANDOFF_ROLLBACK_PENDING')
            raise
        finally:
            with self.lock:
                if needs_start:
                    self.transitioning.discard(target)

    def handoff_finish(self, owner, *, completed=True, ticket=None):
        with self._resource_guard():
            return self._handoff_finish(owner, completed=completed, ticket=ticket)

    def _handoff_finish(self, owner, *, completed=True, ticket=None):
        """Finish or cancel; a busy model is never stopped."""
        with self.lock:
            state = self.handoff
            if state is None or state['owner'] != owner:
                raise AdmissionError(404, 'HANDOFF_NOT_OWNED')
            if ticket is not None and not hmac.compare_digest(state['ticket'], ticket):
                raise AdmissionError(403, 'HANDOFF_TICKET_INVALID')
            if state['expires'] is None:
                raise AdmissionError(429, 'HANDOFF_NOT_READY')
            if self.transitioning:
                raise AdmissionError(429, 'MODEL_TRANSITION_BUSY')
            action = 'complete' if completed else 'abort'
            if state.get('final_action') not in (None, action):
                raise AdmissionError(409, 'HANDOFF_OUTCOME_ALREADY_COMMITTED')
            victim = state['from'] if completed else (state['to'] if state.get('started_target') else None)
            if completed and victim not in self.running():
                # The source model can be nonresident in a general handoff.
                # Reclaim an idle unrelated resident only if a third exists.
                loaded = self.running()
                if len(loaded) > self.max_loaded:
                    candidates = [m for m in loaded if m != state['to']
                                  and self.active[m] == 0]
                    if not candidates:
                        raise AdmissionError(429, 'HANDOFF_MODEL_LEASED')
                    victim = min(candidates,
                                 key=lambda m:(self.specs[m]['warm'],
                                               self.used[m] or 0, m))
            if victim is None:
                old = self.handoff
                self.handoff = None
                try:
                    self._persist_handoff()
                except BaseException:
                    self.handoff = old
                    raise
                return
            if self.active[victim]:
                raise AdmissionError(429, 'HANDOFF_MODEL_LEASED')
            if victim in self.orphaned:
                raise AdmissionError(503, 'ORPHANED_LEASE_RECOVERY_PENDING')
            # A crash after the stop must not reverse completion into an
            # expiry-abort which would evict the new target model.
            old_action = state.get('final_action')
            state['final_action'] = action
            try:
                self._persist_handoff()
            except BaseException:
                state['final_action'] = old_action
                raise
            self.transitioning.add(victim)
        try:
            # Recovery is idempotent: a previous stop may have succeeded even
            # when its confirmation failed. Never stop an already-absent model.
            if self.driver.running(self.specs[victim]):
                self.driver.stop(self.specs[victim])
            if self.driver.running(self.specs[victim]):
                raise AdmissionError(503, 'HANDOFF_STOP_NOT_CONFIRMED')
            with self.lock:
                old = self.handoff
                self.handoff = None
                try:
                    self._persist_handoff()
                except BaseException:
                    self.handoff = old
                    raise
        finally:
            with self.lock:
                self.transitioning.discard(victim)

    def handoff_expire(self):
        with self.lock:
            state = self.handoff
            if state is None or state['expires'] is None or self.clock() < state['expires']:
                return False
            owner = state['owner']
        # Preserve a previously committed completion across a Gate crash.
        self.handoff_finish(owner, completed=state.get('final_action') == 'complete')
        return True

    def reap(self):
        with self._resource_guard():
            return self._reap()

    def _reap(self):
        """Reclaim idle backends and restore explicitly configured warm models.

        A transition is reserved under the lock, but slow Docker stop/start
        runs outside it. Acquiring the transitioning model fails closed; an
        already-ready model may still acquire a lease concurrently.
        """
        self.recover_orphans()
        for _ in range(2 * len(self.specs)):
            with self.lock:
                if self.transitioning or self.handoff:
                    return
                loaded = self.running()
                # The personal on-demand DASD must enter the idle TTL
                # policy even if first observed after Gate startup. Keep
                # existing other-model/legacy lifecycle semantics unchanged.
                if (self.personal_model_resource_profile and 'dasd4b' in self.specs
                        and not self.active['dasd4b'] and 'dasd4b' not in self.orphaned):
                    if 'dasd4b' not in loaded:
                        self.used['dasd4b'] = None
                    elif self.used['dasd4b'] is None:
                        self.used['dasd4b'] = self.clock()
                choice = None
                if len(loaded) > self.max_loaded:
                    available = [m for m in loaded if not self.active[m] and m not in self.orphaned]
                    if available:
                        victim = min(available, key=lambda m:(self.specs[m]['warm'], self.used[m] or 0,m))
                        choice = ('stop', victim)
                else:
                    for model in loaded:
                        if (self.active[model] or model in self.orphaned or
                                (self.restore_warm and self.specs[model]["warm"])):
                            continue
                        last = self.used[model]
                        if last is not None and self.clock() - last >= self.idle_seconds:
                            choice = ('stop', model)
                            break
                if choice is None:
                    preferred = sorted(m for m in self.specs if self.specs[m]["warm"]
                                       and m not in loaded and m not in self.orphaned)
                    if (not self.restore_warm or not preferred or self.waiters
                            or len(loaded)>=self.max_loaded):
                        return
                    choice = ("start",preferred[0])
                action, model = choice
                if action == "stop":
                    self.transitioning.add(model)
            if action == "start":
                # Reuse the same ready check, rollback, capacity and lease
                # accounting as a cold inference; never evict for warm restore.
                self._acquire(model,warm_only=True)
                self._release(model)
                continue
            try:
                self.driver.stop(self.specs[model])
                if self.driver.running(self.specs[model]):
                    raise AdmissionError(503, 'IDLE_STOP_NOT_CONFIRMED')
                with self.lock:
                    if self.personal_model_resource_profile and model == 'dasd4b':
                        # A later residence must not inherit this expired TTL.
                        self.used[model] = None
            finally:
                with self.lock:
                    self.transitioning.discard(model)
        raise AdmissionError(503, 'REAPER_TRANSITION_LIMIT')


def native_direct_profile_enabled(spec, model):
    """Existing owner policy selects this specialist API; never on by default."""
    return model in PERSONAL_NATIVE_MODELS and spec.get('native_direct_api') is True


def assert_personal_dasd_on_demand(coordinator, model, client, payload):
    """Advisory/owner qualification is a native request class, not proof of difficulty.

    The existing authenticated endpoint and owner policy remain authority.
    The client and purpose labels are routing constraints, not credentials.
    Run this before token counting or acquiring a cold model lease.
    """
    if model != 'dasd4b' or not coordinator.personal_model_resource_profile:
        return
    support=payload.get('ai_core_inference')
    if (client != 'debug-ai'
            or not native_direct_profile_enabled(coordinator.specs[model],model)
            or not isinstance(support,dict)
            or support.get('purpose') not in ('advisory','qualification')):
        raise AdmissionError(403,'DASD_ON_DEMAND_ADVISORY_REQUIRED')


def validate_native_owner_controls(payload):
    """Keep a single canonical admitted output/context/identity contract.

    llama.cpp b13409 server-common.cpp L1765-1772 forwards native fields
    and lets n_predict override max_tokens. server-schema.cpp L46-70
    also aliases max_completion_tokens and n/n_cmpl. A receipt limited to
    max_tokens / one existing lease cannot authorize a second bound, slot,
    weight, context-shift or template-owned thinking-tag override.
    Preserve canonical sampling, cache_prompt, Tool/response schemas and
    reasoning-budget/format/effort controls. No physical application claim.
    """
    if 'cache_prompt' in payload and type(payload['cache_prompt']) is not bool:
        raise AdmissionError(422,'INVALID_INFERENCE_SUPPORT_CACHE' if 'ai_core_inference' in payload
                             else 'NATIVE_DIRECT_CACHE_FLAG_INVALID')
    if any(key in payload for key in ('n_predict','max_completion_tokens')):
        raise AdmissionError(422,'NATIVE_DIRECT_OUTPUT_BUDGET_ALIAS_FORBIDDEN')
    if ('n_cmpl' in payload or ('n' in payload and (type(payload['n']) is not int or payload['n']!=1))):
        raise AdmissionError(422,'NATIVE_DIRECT_COMPLETION_COUNT_INVALID')
    if any(key in payload for key in ('id_slot','slot_id','n_keep','n_discard','n_cache_reuse')):
        raise AdmissionError(422,'NATIVE_DIRECT_CONTEXT_OVERRIDE_NOT_AUTHORIZED')
    if 'lora' in payload:
        raise AdmissionError(422,'ADAPTER_OVERRIDE_NOT_AUTHORIZED')
    if any(key in payload for key in ('reasoning_budget_start_tag','reasoning_budget_end_tag','reasoning_budget_end_tags')):
        raise AdmissionError(422,'NATIVE_DIRECT_REASONING_TAG_OVERRIDE_FORBIDDEN')
    # Installed llama.cpp bd4f514db server-schema.cpp (reasoning_budget_message)
    # tokenizes this caller string and prepends it to the forced end sequence.
    # Its sampler emits that sequence after the reasoning ceiling is exhausted;
    # it is not covered by our reasoning + answer-reserve admission arithmetic.
    # Keep the existing native owner/template default and allow an explicit
    # empty no-addition value, but do not admit caller-specified extra tokens.
    if 'reasoning_budget_message' in payload and payload['reasoning_budget_message'] != '':
        raise AdmissionError(422,'NATIVE_DIRECT_REASONING_MESSAGE_OVERRIDE_FORBIDDEN')


def validate_native_direct_payload(model, payload, reserve_header, *, harness_owned_reserve=False):
    """Admit a budget intent; this is not proof of backend thinking execution."""
    validate_native_owner_controls(payload)
    requested = payload.get('max_tokens')
    if type(requested) is not int or requested < 1:
        raise AdmissionError(422, 'LOCAL_CHAT_TOKEN_BUDGET_INVALID')
    fields = [key for key in ('reasoning_budget_tokens', 'thinking_budget_tokens') if key in payload]
    if 'reasoning_budget' in payload or len(fields) > 1:
        raise AdmissionError(422, 'NATIVE_DIRECT_REASONING_BUDGET_INVALID')
    # Pinned llama.cpp b13409 server-common.cpp L1698-1719 applies
    # reasoning_effort=none/off AFTER template enable_thinking, disabling
    # thinking despite a positive reasoning ceiling or explicit true.
    # Specialist native and MiMo common-support requests cannot carry
    # that contradictory intent. Preserve the existing separately owned
    # bare MiMo Harness wire. Admission is not thinking application proof.
    template = payload.get('chat_template_kwargs')
    # The common support profile requires an object and a real boolean.
    # Preserve that same typed native intent in bare specialist requests,
    # before either tokenizer or generation can acquire a lease. The
    # separately owned bare MiMo Harness wire remains unchanged.
    if model in PERSONAL_NATIVE_MODELS and 'chat_template_kwargs' in payload and (
            not isinstance(template, dict) or ('enable_thinking' in template
                and type(template['enable_thinking']) is not bool)):
        raise AdmissionError(422, 'PERSONAL_PROFILE_THINKING_INVALID')
    positive_reasoning = bool(fields and type(payload[fields[0]]) is int and payload[fields[0]] > 0)
    if ((model in PERSONAL_NATIVE_MODELS or model == 'mimo9b' and not harness_owned_reserve)
            and payload.get('reasoning_effort') in ('none', 'off')
            and (model == 'dasd4b' or positive_reasoning
                 or isinstance(template, dict) and template.get('enable_thinking') is True)):
        raise AdmissionError(422, 'PERSONAL_PROFILE_THINKING_CONFLICT')
    if model == 'dasd4b':
        if (payload.get('tools') or payload.get('functions')
                or payload.get('tool_choice') not in (None, 'none')
                or payload.get('function_call') not in (None, 'none')
                or any(isinstance(message, dict) and (message.get('role') in ('tool','function')
                         or message.get('tool_calls') or message.get('function_call'))
                       for message in (payload.get('messages') if isinstance(payload.get('messages'),list) else []))):
            raise AdmissionError(422, 'NATIVE_DIRECT_TOOLS_NOT_SUPPORTED')
        if not fields:
            raise AdmissionError(422, 'NATIVE_DIRECT_REASONING_BUDGET_INVALID')
    if fields:
        budget = payload[fields[0]]
        if type(budget) is not int or not 0 <= budget < requested:
            raise AdmissionError(422, 'NATIVE_DIRECT_REASONING_BUDGET_INVALID')
        # DASD's existing native thinking-only contract cannot admit a zero
        # reasoning ceiling. b13409 common/reasoning-budget.cpp L89-92 and
        # L245-247 immediately force the end when the budget is zero and the
        # template has reasoning tags. This is intent validation, not proof
        # of native application or a minimum quality/tuning recommendation.
        if model == 'dasd4b' and budget == 0:
            raise AdmissionError(422, 'PERSONAL_PROFILE_DASD_THINKING_REQUIRED')
        # A caller explicitly disabling thinking cannot request a positive
        # reasoning ceiling. The existing personal support profile already
        # rejects this contradiction; apply the same fact to the bare path.
        template=payload.get('chat_template_kwargs')
        if budget>0 and isinstance(template,dict) and template.get('enable_thinking') is False:
            raise AdmissionError(422, 'PERSONAL_PROFILE_THINKING_CONFLICT')
        # Bare MiMo Harness has an existing caller-owned answer/continuation
        # allocation; never introduce a new required reserve header there.
        if not harness_owned_reserve and (not isinstance(reserve_header, str)
                or not re.fullmatch(r'[1-9][0-9]{0,8}', reserve_header)
                or budget + int(reserve_header) > requested):
            raise AdmissionError(422, 'NATIVE_DIRECT_ANSWER_RESERVE_INVALID')
    elif reserve_header is not None and not harness_owned_reserve:
        raise AdmissionError(422, 'NATIVE_DIRECT_ANSWER_RESERVE_INVALID')




COVE_SCHEMA = 'gace.ai-core.independent-cove/v1'


def bounded_mimo_phase_question(spec,model,client,payload,phase_key,purpose,prefix):
    support = payload.get('ai_core_inference')
    if model != 'mimo9b' or client != 'debug-ai' or spec.get('native_direct_api') is not True:
        raise AdmissionError(403,prefix+'_NOT_ADMITTED')
    if (not isinstance(support,dict) or support.get('purpose') != purpose
            or support.get('budget_mode') not in (('explicit','auto') if phase_key=='ai_core_reflection' else ('explicit',))
            or payload.get('stream',False) is not False):
        raise AdmissionError(422,prefix+'_REQUEST_INVALID')
    allowed = {'model','messages','max_tokens','stream','ai_core_inference',phase_key,
        'reasoning_budget_tokens','thinking_budget_tokens','cache_prompt','chat_template_kwargs',
        'temperature','top_p','min_p','top_k','seed','presence_penalty','frequency_penalty','repeat_penalty'}
    if set(payload) - allowed or payload.get('cache_prompt',False) is not False:
        raise AdmissionError(422,prefix+'_REQUEST_INVALID')
    template = payload.get('chat_template_kwargs',{})
    if (not isinstance(template,dict) or set(template)-{'enable_thinking'}
            or ('enable_thinking' in template and type(template['enable_thinking']) is not bool)):
        raise AdmissionError(422,prefix+'_REQUEST_INVALID')
    rows = payload.get('messages')
    if (not isinstance(rows,list) or len(rows) != 1 or not isinstance(rows[0],dict)
            or set(rows[0]) != {'role','content'} or rows[0]['role'] != 'user'):
        raise AdmissionError(422,prefix+'_QUESTION_REQUIRED')
    question = rows[0]['content']
    return question


def validate_phase_hash(text,digest,prefix):
    if (not isinstance(text,str) or not text.strip() or len(text) > 32768
            or not isinstance(digest,str) or not re.fullmatch(r'[a-f0-9]{64}',digest)):
        raise AdmissionError(422,prefix+'_BINDING_INVALID')
    try:
        actual = hashlib.sha256(text.encode('utf-8')).hexdigest()
    except UnicodeEncodeError as exc:
        raise AdmissionError(422,prefix+'_BINDING_INVALID') from exc
    if not hmac.compare_digest(digest,actual):
        raise AdmissionError(422,prefix+'_BINDING_MISMATCH')


def prepare_independent_cove(spec, model, client, payload):
    """Single explicit model-local verification call; no draft or old context on wire."""
    support = payload.get('ai_core_inference')
    if 'ai_core_cove' not in payload:
        if isinstance(support,dict) and support.get('purpose') == 'independent_cove':
            raise AdmissionError(422,'INDEPENDENT_COVE_REQUIRED')
        return None
    question = bounded_mimo_phase_question(spec,model,client,payload,'ai_core_cove','independent_cove','INDEPENDENT_COVE')
    cove = payload.pop('ai_core_cove')
    if (not isinstance(cove,dict) or set(cove) != {'schema','draft','question_sha256','draft_sha256'}
            or cove['schema'] != COVE_SCHEMA):
        raise AdmissionError(422,'INDEPENDENT_COVE_REQUEST_INVALID')
    draft = cove['draft']
    for text,digest in ((question,cove['question_sha256']),(draft,cove['draft_sha256'])):
        validate_phase_hash(text,digest,'INDEPENDENT_COVE')
    try:
        try:
            from .mimo_reasoning_support import independent_cove_prompt
        except ImportError:
            from mimo_reasoning_support import independent_cove_prompt
        prompt = independent_cove_prompt(question)
    except (ValueError,TypeError,KeyError) as exc:
        raise AdmissionError(422,'INDEPENDENT_COVE_QUESTION_UNAVAILABLE') from exc
    payload['messages'] = prompt
    payload['cache_prompt'] = False
    # The caller's draft is never in the provider payload and never in a
    # metric/journal. The local comparison retains it only until HTTP return.
    return {'question':question,'draft':draft,'question_sha256':cove['question_sha256'],
        'draft_sha256':cove['draft_sha256']}


def independent_cove_receipt(state, decoded):
    result = {'schema':'ai-core.mimo-reasoning-support-cove-observation/v1',
        'phase_schema':COVE_SCHEMA,'comparison_status':'NOT_EVALUATED',
        'analysis_status':'NOT_EVALUATED_OUTPUT_MISSING',
        'model_reported_status':None,'independent_dispatch_verified':True,
        'gate_single_dispatch_observed':True,'physical_context_isolation_status':'UNCONFIRMED',
        'cache_prompt_requested':False,'semantic_verified':False,'formal_acceptance_claimed':False,
        'model_self_correction_verified':False,
        'question_sha256':state['question_sha256'],'draft_sha256':state['draft_sha256']}
    choices = decoded.get('choices') if isinstance(decoded,dict) else None
    if not isinstance(choices,list) or len(choices)!=1 or not isinstance(choices[0],dict):
        return result
    choice = choices[0]
    message = choice.get('message')
    answer = message.get('content') if isinstance(message,dict) else None
    if (not isinstance(answer,str) or not answer.strip() or choice.get('finish_reason') != 'stop'
            or message.get('tool_calls') or message.get('function_call')):
        return result
    try:
        try:
            from .mimo_reasoning_support import audit_independent_cove
        except ImportError:
            from mimo_reasoning_support import audit_independent_cove
        result.update(audit_independent_cove(state['question'],state['draft'],answer))
        # This is only Gate-level evidence of one isolated provider request;
        # actual backend/KV isolation and semantic correctness remain unknown.
        result['independent_dispatch_verified'] = True
    except (ValueError,TypeError,KeyError,OverflowError):
        result['comparison_status'] = 'NOT_EVALUATED_HELPER_ERROR'
        result['analysis_status'] = 'NOT_EVALUATED_HELPER_ERROR'
    return result


REFLECTION_SCHEMA = 'gace.ai-core.reflection/v1'


def prepare_reflection(spec,model,client,payload):
    support = payload.get('ai_core_inference')
    if 'ai_core_reflection' not in payload:
        if isinstance(support,dict) and support.get('purpose') in ('self_check','revision'):
            raise AdmissionError(422,'REFLECTION_REQUIRED')
        return None
    envelope = payload.get('ai_core_reflection')
    if not isinstance(envelope,dict) or envelope.get('phase') not in ('self_check','revision'):
        raise AdmissionError(422,'REFLECTION_REQUEST_INVALID')
    phase = envelope['phase']
    question = bounded_mimo_phase_question(spec,model,client,payload,'ai_core_reflection',phase,'REFLECTION')
    base = {'schema','phase','question_sha256','draft_sha256','draft'}
    if envelope.get('schema') != REFLECTION_SCHEMA or not (set(envelope)==base
            or (phase=='revision' and set(envelope)==base|{'critique','critique_sha256'})):
        raise AdmissionError(422,'REFLECTION_REQUEST_INVALID')
    draft,critique = envelope['draft'],envelope.get('critique')
    validate_phase_hash(question,envelope['question_sha256'],'REFLECTION')
    validate_phase_hash(draft,envelope['draft_sha256'],'REFLECTION')
    if 'critique' in envelope:
        validate_phase_hash(critique,envelope['critique_sha256'],'REFLECTION')
    try:
        try:
            from .mimo_reasoning_support import prepare_reflection_prompt
        except ImportError:
            from mimo_reasoning_support import prepare_reflection_prompt
        auto_tokens = payload.get('max_tokens') if support.get('budget_mode')=='auto' else None
        if support.get('budget_mode')=='auto' and (type(auto_tokens) is not int or not 2<=auto_tokens<=999999999):
            raise ValueError('REFLECTION_REQUEST_INVALID')
        prompt,issue_count,critique_count,analysis = prepare_reflection_prompt(question,draft,phase,critique,
            auto_completion_max_tokens=auto_tokens)
    except (ValueError,TypeError,KeyError) as exc:
        code=str(exc)
        raise AdmissionError(422,code if re.fullmatch(r'REFLECTION_[A-Z_]{1,60}',code) else 'REFLECTION_PLAN_INVALID') from exc
    payload.pop('ai_core_reflection')
    payload['messages']=prompt
    payload['cache_prompt']=False
    return {'phase':phase,'question':question,'question_sha256':envelope['question_sha256'],
        'draft_sha256':envelope['draft_sha256'],'critique_sha256':envelope.get('critique_sha256'),
        'deterministic_issue_count':issue_count,'critique_issue_count':critique_count,'analysis':analysis}


def reflection_receipt(state,decoded):
    receipt = {'schema':'gace.ai-core.reflection-observation/v1','phase_schema':REFLECTION_SCHEMA,
        'phase':state['phase'],'question_sha256':state['question_sha256'],'draft_sha256':state['draft_sha256'],
        'critique_sha256':state['critique_sha256'],'deterministic_issue_count':state['deterministic_issue_count'],
        'critique_issue_count':state['critique_issue_count'],'gate_single_dispatch_observed':True,
        'cache_prompt_requested':False,'physical_context_isolation_status':'UNCONFIRMED',
        'semantic_verified':False,'formal_acceptance_claimed':False,'model_self_correction_verified':False,
        'analysis_status':'NOT_EVALUATED_OUTPUT_MISSING','model_reported_verdict':None,'candidate_issue_count':None}
    choices=decoded.get('choices') if isinstance(decoded,dict) else None
    if not isinstance(choices,list) or len(choices)!=1 or not isinstance(choices[0],dict):
        return receipt
    choice=choices[0]
    message=choice.get('message')
    answer=message.get('content') if isinstance(message,dict) else None
    if not isinstance(answer,str) or not answer.strip() or choice.get('finish_reason')!='stop' or message.get('tool_calls') or message.get('function_call'):
        return receipt
    try:
        try:
            from .mimo_reasoning_support import observe_reflection_result
        except ImportError:
            from mimo_reasoning_support import observe_reflection_result
        receipt.update(observe_reflection_result(state['question'],state['phase'],answer))
    except (ValueError,TypeError,KeyError,OverflowError):
        receipt['analysis_status']='NOT_EVALUATED_HELPER_ERROR'
    return receipt


CONTINUATION_PURPOSE = 'model_local_continuation'


def prepare_model_local_continuation(spec,model,client,payload):
    support = payload.get('ai_core_inference')
    if 'ai_core_continuation' not in payload:
        if isinstance(support,dict) and support.get('purpose')==CONTINUATION_PURPOSE:
            raise AdmissionError(422,'MODEL_LOCAL_CONTINUATION_REQUIRED')
        return None
    if model!='mimo9b' or client!='debug-ai' or spec.get('native_direct_api') is not True:
        raise AdmissionError(403,'MODEL_LOCAL_CONTINUATION_NOT_ADMITTED')
    # Explicit next generation only, never auto-select a thinking ceiling
    # from the short continuation tail in place of the original request.
    allowed={'model','messages','max_tokens','stream','ai_core_inference','ai_core_continuation',
        'reasoning_budget_tokens','thinking_budget_tokens','cache_prompt','chat_template_kwargs',
        'temperature','top_p','min_p','top_k','seed','presence_penalty','frequency_penalty','repeat_penalty'}
    template=payload.get('chat_template_kwargs',{})
    if (not isinstance(support,dict) or support.get('purpose')!=CONTINUATION_PURPOSE
            or support.get('budget_mode')!='explicit' or payload.get('stream',False) is not False
            or set(payload)-allowed or payload.get('cache_prompt',False) is not False
            or not isinstance(template,dict) or set(template)-{'enable_thinking'}
            or ('enable_thinking' in template and type(template['enable_thinking']) is not bool)):
        raise AdmissionError(422,'MODEL_LOCAL_CONTINUATION_REQUEST_INVALID')
    try:
        try:
            from .model_local_continuation import prepare_visible_continuation
        except ImportError:
            from model_local_continuation import prepare_visible_continuation
        original,projected,receipt=prepare_visible_continuation(payload.get('messages'),payload['ai_core_continuation'])
    except (ValueError,TypeError,KeyError) as error:
        code=str(error)
        raise AdmissionError(422,code if re.fullmatch(r'MODEL_LOCAL_CONTINUATION_[A-Z_]{1,60}',code) else 'MODEL_LOCAL_CONTINUATION_REQUEST_INVALID') from error
    payload.pop('ai_core_continuation')
    payload['messages']=projected
    payload['cache_prompt']=False
    return {'original_messages':original,'receipt':receipt}


def model_local_continuation_budget(spec,payload,state,diagnostic):
    """Same authorized lease, same prepared settings; measure, never auto-compact.

    An owner projection is useful only after a measured full-reserve refusal
    and only if the exact candidate is smaller in native tokens and fits.
    The existing Gate remains the single generation/lease owner.
    """
    receipt=state['receipt']
    if receipt['mode']=='owner_projection':
        original={**payload,'messages':state['original_messages']}
        prior={}
        try:
            local_chat_token_budget(spec,original,diagnostic=prior)
        except AdmissionError as error:
            if error.code!='LOCAL_CHAT_CONTEXT_INSUFFICIENT':
                raise
        if prior.get('full_request_fits') is not False:
            raise AdmissionError(422,'MODEL_LOCAL_CONTINUATION_PROJECTION_NOT_REQUIRED')
        context,effective=local_chat_token_budget(spec,payload,diagnostic=diagnostic)
        if (prior.get('context_tokens') != context or prior.get('requested_max_tokens') != diagnostic.get('requested_max_tokens')):
            raise AdmissionError(503,'MODEL_LOCAL_CONTINUATION_CONTEXT_CHANGED')
        # The old apply-template/tokenize fallback and native chat count
        # are separately supported, not proven equivalent on this request.
        # A change between the two observations cannot certify reduction.
        if prior.get('fallback') != diagnostic.get('fallback'):
            raise AdmissionError(503,'MODEL_LOCAL_CONTINUATION_COUNT_METHOD_CHANGED')
        if diagnostic['input_tokens']>=prior['input_tokens']:
            raise AdmissionError(422,'MODEL_LOCAL_CONTINUATION_PROJECTION_NOT_REDUCED')
        original_count=prior['input_tokens']
    else:
        context,effective=local_chat_token_budget(spec,payload,diagnostic=diagnostic)
        original_count=diagnostic['input_tokens']
    if effective != payload['max_tokens'] or diagnostic.get('full_request_fits') is not True:
        raise AdmissionError(422,'LOCAL_CHAT_CONTEXT_INSUFFICIENT')
    receipt.update({'context_tokens':context,'input_tokens_before_projection':original_count,
        'input_tokens':diagnostic['input_tokens'],
        'input_tokens_reduced':original_count-diagnostic['input_tokens'],
        'requested_max_tokens':payload['max_tokens'],'effective_max_tokens':effective,
        'full_request_fits':True,'dispatch_status':'NOT_EXECUTED'})
    return context,effective


def model_local_continuation_receipt(state,decoded):
    receipt={**state['receipt'],'dispatch_status':'GENERATION_RESPONSE_OBSERVED',
        'output_status':'UNKNOWN','gate_single_dispatch_observed':True}
    usage=decoded.get('usage') if isinstance(decoded,dict) else None
    observed=usage.get('prompt_tokens') if isinstance(usage,dict) else None
    receipt['provider_prompt_tokens_alignment']=('UNKNOWN' if type(observed) is not int else
        'MATCH' if observed==receipt['input_tokens'] else 'MISMATCH')
    choices=decoded.get('choices') if isinstance(decoded,dict) else None
    if not isinstance(choices,list) or len(choices)!=1 or not isinstance(choices[0],dict):
        return receipt
    choice=choices[0]; message=choice.get('message')
    if not isinstance(message,dict) or message.get('tool_calls') or message.get('function_call'):
        return receipt
    content=message.get('content'); finish=choice.get('finish_reason')
    if isinstance(content,str) and content.strip() and finish in ('stop','length'):
        try:
            receipt['visible_output_sha256']=hashlib.sha256(content.encode('utf-8')).hexdigest()
        except UnicodeEncodeError:
            return receipt
        receipt['output_status']='VISIBLE_STOP' if finish=='stop' else 'VISIBLE_OUTPUT_LIMIT'
    return receipt


def resident_only_case_digest(payload):
    # Exact caller body, canonical model already selected; stream bound separately.
    raw=json.dumps(dict(payload,stream=False),sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def resident_only_qualification_request(spec,model,client,payload,header,wait_ms,*,preflight):
    """Existing bearer and owner policy; admission restriction, not new rights.
    Header is not a security principal. Callers must first verify deployed source.
    The configured canonical case binds tokenization and generation, with an
    explicit separate stream selection. Never claim global lifecycle exclusion.
    """
    if header is None:
        return None
    if header!='1':
        raise AdmissionError(422,'RESIDENT_ONLY_HEADER_INVALID')
    policy=spec.get('resident_only_qualification')
    support=payload.get('ai_core_inference')
    if (policy is None or client!='debug-ai' or type(support) is not dict
            or support.get('schema')!=INFERENCE_SUPPORT_SCHEMA or support.get('purpose')!='qualification'):
        raise AdmissionError(403,'RESIDENT_ONLY_QUALIFICATION_NOT_ADMITTED')
    try:
        validate_resident_only_qualification_policy(model,spec)
    except ValueError as exc:
        raise AdmissionError(403,'RESIDENT_ONLY_QUALIFICATION_NOT_ADMITTED') from exc
    if wait_ms!=0:
        raise AdmissionError(422,'RESIDENT_ONLY_WAIT_FORBIDDEN')
    if payload.get('stream',False) is not (False if preflight else policy['stream']):
        raise AdmissionError(422,'RESIDENT_ONLY_STREAM_MISMATCH')
    # Existing auth and exact canonical model already validated by caller.
    try:
        digest=resident_only_case_digest(payload)
    except (TypeError,ValueError,UnicodeEncodeError) as exc:
        raise AdmissionError(422,'RESIDENT_ONLY_CASE_INVALID') from exc
    if not hmac.compare_digest(digest,policy['request_sha256']):
        raise AdmissionError(403,'RESIDENT_ONLY_CASE_NOT_ADMITTED')
    return {'schema':'gace.ai-core.resident-only-qualification/v1','request_sha256':digest,
            'status':'RESIDENT_LEASE_ADMITTED','dispatch_lifecycle':'NO_COLD_START_OR_EVICTION',
            'external_exclusion':'NOT_ATTESTED','weight_identity':'NOT_VERIFIED'}

def prepare_inference_support(spec, model, client, payload, reserve_header, *, reflection_analysis=None):
    """Prepare the actual native request, never a second inference/lease path.

    The Gate's existing bearer auth is the boundary; client labels alone do not
    confer authority. The owner must opt in for the physical model.
    """
    if 'ai_core_inference' not in payload:
        return None
    if (model not in INFERENCE_SUPPORT_MODELS or spec.get('native_direct_api') is not True
            or not (client == 'debug-ai' or (model == 'mimo9b' and client == 'mimo-harness'))):
        raise AdmissionError(403, 'INFERENCE_SUPPORT_NOT_ADMITTED')
    try:
        from .personal_inference_profile import PERSONAL_IDENTITIES, validate_personal_inference_profile, apply_native_inference_defaults
    except ImportError:
        from personal_inference_profile import PERSONAL_IDENTITIES, validate_personal_inference_profile, apply_native_inference_defaults
    if payload.get('model') != PERSONAL_IDENTITIES[model][0]:
        raise AdmissionError(422, 'PERSONAL_PROFILE_ROUTE_MISMATCH')
    validate_native_owner_controls(payload)
    support = payload.pop('ai_core_inference')
    if (not isinstance(support, dict) or set(support) != {'schema','purpose','budget_mode','answer_reserve_tokens'}
            or support['schema'] != INFERENCE_SUPPORT_SCHEMA
            or not isinstance(support['purpose'],str) or not re.fullmatch(r'[a-z][a-z0-9_-]{0,31}',support['purpose'])
            or support['budget_mode'] not in ('auto','explicit','native_ceiling')):
        raise AdmissionError(422, 'INVALID_INFERENCE_SUPPORT')
    requested, reserve = payload.get('max_tokens'), support['answer_reserve_tokens']
    if (type(requested) is not int or requested < 1 or type(reserve) is not int or not 0 < reserve <= requested
            or requested > 999999999 or (reserve_header is not None and reserve_header != str(reserve))):
        raise AdmissionError(422, 'NATIVE_DIRECT_ANSWER_RESERVE_INVALID')
    mode = support['budget_mode']
    try:
        settings_source = apply_native_inference_defaults(model,spec.get('native_inference_defaults',{}),payload,support)
    except (ValueError,TypeError,OverflowError) as exc:
        code = str(exc)
        raise AdmissionError(422,code if re.fullmatch(r'PERSONAL_PROFILE_[A-Z_]{1,60}',code) else 'PERSONAL_PROFILE_REQUEST_INVALID') from exc
    fields = [key for key in ('reasoning_budget_tokens','thinking_budget_tokens') if key in payload]
    level = None
    analysis = None
    budget_selection_reason = None
    if 'cache_prompt' in payload and type(payload['cache_prompt']) is not bool:
        raise AdmissionError(422, 'INVALID_INFERENCE_SUPPORT_CACHE')
    if mode == 'native_ceiling':
        # DASD advisory uses the source-evidenced previous native full
        # allocation, but Core, not Lord, selects the physical ceiling.
        # The owner retains max_tokens and the exact answer reserve as intent.
        if model != 'dasd4b' or support['purpose'] != 'advisory' or client != 'debug-ai' or fields or reserve != 768 or requested <= reserve or 'reasoning_budget' in payload:
            raise AdmissionError(422, 'INFERENCE_SUPPORT_NATIVE_CEILING_UNAVAILABLE')
        payload['reasoning_budget_tokens'] = requested - reserve
        fields = ['reasoning_budget_tokens']
    if mode == 'auto':
        if model != 'mimo9b' or fields or reserve >= requested or 'reasoning_budget' in payload:
            raise AdmissionError(422, 'INFERENCE_SUPPORT_AUTO_UNAVAILABLE')
        messages = payload.get('messages')
        if not isinstance(messages, list):
            raise AdmissionError(422, 'INFERENCE_SUPPORT_QUESTION_REQUIRED')
        user_turns = [m.get('content') for m in messages if isinstance(m,dict) and m.get('role') == 'user']
        if (not user_turns or not all(isinstance(turn,str) for turn in user_turns)
                or not user_turns[-1].strip()):
            # The text-only auto heuristic cannot assess non-text historical
            # user requirements. Explicit caller budgeting remains available.
            raise AdmissionError(422, 'INFERENCE_SUPPORT_QUESTION_REQUIRED')
        try:
            try:
                from .mimo_reasoning_support import plan_reasoning_support
            except ImportError:
                from mimo_reasoning_support import plan_reasoning_support
            # Only the heuristic projection is aggregated; preserve every
            # original message and role for the native tokenizer/generation.
            # The existing character/marker bound applies to the whole user
            # history, not each turn independently. No supersession/semantic
            # inference and no assistant/tool text elevated into user input.
            analysis = (reflection_analysis if reflection_analysis is not None else
                        plan_reasoning_support('\n\n'.join(user_turns),requested,wire_enabled=True))
            plan = analysis['thinking_budget_plan']
            if plan is None:
                if analysis.get('analysis_status') != 'NOT_EVALUATED_INPUT_LIMIT':
                    raise AdmissionError(422, 'INFERENCE_SUPPORT_AUTO_UNAVAILABLE')
                # The helper's character/marker analysis bound is not the
                # physical tokenizer limit. Preserve the entire user context,
                # caller reserve, and bounded native maximum; make no heuristic
                # difficulty/semantic claim. Actual capacity is measured below.
                budget = requested-reserve
                budget_selection_reason = 'conservative_full_caller_ceiling_input_limit'
            else:
                # Existing given-input heuristic only: not a general difficulty proof.
                level = plan['difficulty']['level']
                reserve = max(reserve,plan['answer_token_reserve'])
                budget = min(plan['thinking_token_ceiling_estimate'], requested-reserve)
        except (ValueError, TypeError, KeyError) as exc:
            raise AdmissionError(422, 'INFERENCE_SUPPORT_PLAN_INVALID') from exc
        params = payload.get('chat_template_kwargs',{})
        if not isinstance(params,dict) or params.get('enable_thinking',True) is not True or budget <= 0:
            raise AdmissionError(422, 'INFERENCE_SUPPORT_PLAN_INVALID')
        payload['chat_template_kwargs'] = {**params,'enable_thinking':True}
        payload['reasoning_budget_tokens'] = budget
        # Preserve the existing MiMo cache default; do not force this on other models.
        payload.setdefault('cache_prompt',True)
        fields = ['reasoning_budget_tokens']
    validate_native_direct_payload(model,payload,str(reserve) if fields else None)
    if len(fields) == 1 and fields[0] == 'thinking_budget_tokens':
        payload['reasoning_budget_tokens'] = payload.pop(fields[0])
    reasoning = payload.get('reasoning_budget_tokens')
    try:
        profile_receipt = validate_personal_inference_profile(model,support['purpose'],payload,support)
        if model=='dasd4b' and (profile_receipt['sampling_requested']['temperature'] != 1
                or profile_receipt['sampling_requested']['top_p'] != 1 or profile_receipt['thinking_requested'] is not True):
            raise ValueError('PERSONAL_PROFILE_DASD_OFFICIAL_SETTINGS_REQUIRED')
        if model=='dasd4b':
            # Transplant Lord's existing native-only system prefix; never trim
            # or replace the original task requirements. Both token preflight
            # and generation use this exact prepared payload.
            prefix='You are a helpful assistant.\n'
            messages=payload.get('messages')
            if not isinstance(messages,list):
                raise ValueError('PERSONAL_PROFILE_DASD_MESSAGES_INVALID')
            index=next((i for i,m in enumerate(messages) if isinstance(m,dict) and m.get('role')=='system'),None)
            if index is None:
                payload['messages']=[{'role':'system','content':prefix},*messages]
            else:
                content=messages[index].get('content')
                if not isinstance(content,str):
                    raise ValueError('PERSONAL_PROFILE_DASD_MESSAGES_INVALID')
                if not content.startswith(prefix) and content != prefix.rstrip('\n'):
                    payload['messages']=[*messages[:index],{**messages[index],'content':prefix+content},*messages[index+1:]]

    except (ValueError, OverflowError) as exc:
        code = str(exc)
        raise AdmissionError(422, code if re.fullmatch(r'PERSONAL_PROFILE_[A-Z_]{1,60}',code) else 'PERSONAL_PROFILE_REQUEST_INVALID') from exc
    return {'schema':INFERENCE_SUPPORT_SCHEMA,'gate_model':model,'model':payload['model'],
            'purpose':support['purpose'],'budget_mode':mode,'requested_max_tokens':requested,
            'answer_reserve_tokens':reserve,'requested_answer_reserve_tokens':support['answer_reserve_tokens'],
            'reasoning_budget_tokens':reasoning,
            'reasoning_budget_status':'UNCONFIRMED' if reasoning is not None else 'NOT_REQUESTED',
            'difficulty_tier':level,'cache_prompt_requested':payload.get('cache_prompt'),
            'weight_identity_status':'NOT_VERIFIED',
            **profile_receipt,
            'settings_source':settings_source,
            **({'budget_selection_reason':budget_selection_reason} if budget_selection_reason is not None else {}),
            **({key:analysis[key] for key in ('analysis_status','constraint_count','condition_relation_count',
                 'self_check_required_if_no_thinking','semantic_verified')} if analysis is not None else {}),
            **({key:analysis[key] for key in ('reallocation_reason','preserve_for_review','verified_parts','total_parts')} if reflection_analysis is not None else {})}


def finish_inference_support(receipt, diagnostic):
    if receipt is not None:
        receipt.update({key:diagnostic[key] for key in ('context_tokens','input_tokens','effective_max_tokens')})
        receipt.update({key:diagnostic[key] for key in ('margin_tokens','full_request_fits','input_reduction_required_tokens') if key in diagnostic})
    return receipt


def exact_context_refusal_capacity(diagnostic):
    """Existing measured native capacity, not an estimated compaction result.

    Keep the original four-field token_budget wire unchanged and expose the
    full calculation only on common opt-in exact-reserve refusals. The caller
    owns original requirements and decides whether to reduce input; no
    generation was authorized and no automatic compression is implied.
    """
    keys=('context_tokens','input_tokens','requested_max_tokens','effective_max_tokens',
          'output_tokens_available','margin_tokens','max_input_tokens_for_full_request',
          'full_request_fits','input_reduction_required_tokens')
    if diagnostic.get('full_request_fits') is not False or not all(k in diagnostic for k in keys):
        return None
    return {key:diagnostic[key] for key in keys}

def exact_context_refusal_receipt(support, diagnostic):
    """Bind a known full-reserve refusal, not a generation or retry permit."""
    capacity = exact_context_refusal_capacity(diagnostic)
    digest = diagnostic.get('prepared_request_sha256')
    method = diagnostic.get('input_count_method')
    if (support is None or capacity is None
            or not isinstance(digest, str) or not re.fullmatch(r'[a-f0-9]{64}', digest)
            or method not in ('NATIVE_CHAT_INPUT_TOKENS', 'APPLY_TEMPLATE_TOKENIZE')
            or capacity['requested_max_tokens'] != support.get('requested_max_tokens')):
        return None
    # Use the already selected owner-bounded intent. Effective max here is
    # measured *available headroom*, not an admitted generation allowance.
    return {'schema':'gace.ai-core.context-refusal/v1',
            **{key:support[key] for key in ('gate_model','model','purpose','budget_mode',
                    'requested_answer_reserve_tokens','answer_reserve_tokens',
                    'reasoning_budget_tokens','reasoning_budget_status')},
            'prepared_request_sha256':digest,'input_count_method':method,
            'requested_max_tokens':capacity['requested_max_tokens'],
            'effective_max_tokens':capacity['effective_max_tokens'],
            'generation_dispatch_status':'NOT_EXECUTED','generation_authorized':False,
            'semantic_verified':False}


def exact_context_refusal_headers(support, diagnostic):
    receipt = exact_context_refusal_receipt(support, diagnostic)
    if receipt is None:
        return ()
    wire = json.dumps(receipt, separators=(',', ':'), ensure_ascii=True)
    # Optional typed metadata cannot disrupt the existing bounded body.
    return (('X-AI-Core-Context-Refusal', wire),) if len(wire) <= 1024 else ()


def inference_audit_receipt(payload, decoded=None, *, streaming=False):
    """Run the bounded existing deterministic helper on visible answer only.

    Streaming headers are sent before completion; never mutate the provider SSE,
    never call another model or claim completed CoVe from these observations.
    """
    receipt = {'schema':'ai-core.mimo-reasoning-support-audit/v1',
        'audit_status':'NOT_EVALUATED_STREAM' if streaming else 'NOT_EVALUATED',
        'semantic_verified':False,'independent_review_performed':False,
        'model_self_correction_verified':False,'formal_acceptance_claimed':False,
        'cove_dispatch_status':'NOT_EXECUTED'}
    if streaming:
        return receipt
    messages, choices = payload.get('messages'), decoded.get('choices') if isinstance(decoded,dict) else None
    if not isinstance(messages,list) or not isinstance(choices,list) or len(choices) != 1:
        return receipt
    question = next((m.get('content') for m in reversed(messages) if isinstance(m,dict) and m.get('role')=='user'),None)
    if isinstance(choices[0],dict) and choices[0].get('finish_reason') == 'length':
        receipt['audit_status'] = 'NOT_EVALUATED_OUTPUT_INCOMPLETE'
        return receipt
    message = choices[0].get('message') if isinstance(choices[0],dict) else None
    answer = message.get('content') if isinstance(message,dict) else None
    if not isinstance(question,str) or not isinstance(answer,str) or not answer.strip():
        return receipt
    try:
        try:
            from .mimo_reasoning_support import audit_reasoning_support
        except ImportError:
            from mimo_reasoning_support import audit_reasoning_support
        metrics = observed_provider_metrics(decoded)
        thinking = metrics.get('reasoning_tokens')
        receipt.update(audit_reasoning_support(question,answer,thinking_observed=type(thinking) is int and thinking > 0))
        receipt['thinking_observation_status'] = ('OBSERVED' if type(thinking) is int and thinking > 0
            else 'ZERO_REPORTED' if thinking == 0 else 'UNKNOWN')
    except (ValueError, TypeError, KeyError, OverflowError):
        receipt['audit_status'] = 'NOT_EVALUATED_HELPER_ERROR'
    return receipt


def scout_correlation_header(headers, model, client, support_receipt):
    # Correlation is caller-supplied diagnostic data, not identity or authority.
    # Only the existing bearer-authenticated, owner-admitted Scout route may
    # emit it. Malformed, duplicate or foreign headers do not affect admission.
    if (model != 'mimo9b' or client != 'mimo-harness'
            or support_receipt is None or support_receipt.get('purpose') != 'code_scout'):
        return None
    values = headers.get_all('X-AI-Core-Scout-Correlation') or []
    return values[0] if len(values) == 1 and re.fullmatch(r'[a-f0-9]{64}', values[0]) else None


def log_scout_correlation(correlation, attempt, event, started, **fields):
    if correlation is None:
        return
    # Existing service stderr only. No request/response text, IDs from the
    # provider, credentials, paths or exception messages. An opaque caller
    # correlation may repeat; the local attempt discriminator is diagnostic.
    try:
        record = {'schema':'gace.ai-core.scout-correlation/v1', 'correlation':correlation,
                  'attempt':attempt, 'event':event, 'elapsed_ms':int((time.monotonic()-started)*1000),
                  **fields}
        sys.stderr.write('AI_CORE_SCOUT_CORRELATION '+json.dumps(record,separators=(',',':'))+'\n')
        sys.stderr.flush()
    except Exception:
        # Observation unavailable is not permission to alter the inference.
        pass


def make_handler(coordinator, model, api_key, *, training_owner=None):
    class Handler(BaseHTTPRequestHandler):
        server_version = 'AICoreModelGate/1'
        def log_message(self, fmt, *args):
            return
        def _auth(self):
            return hmac.compare_digest(self.headers.get('Authorization',''),'Bearer '+api_key)
        def _admission_enabled(self):
            return bool(self.headers.get_all('X-AI-Core-Admission-ID') or
                        self.headers.get_all('X-AI-Core-Cancel-Capability'))
        def _admission_request_length(self, limit):
            # Opt-in and cancel endpoints must not admit ambiguous HTTP framing.
            # Legacy routes with no admission headers preserve their contracts.
            lengths = self.headers.get_all('Content-Length', [])
            if (len(lengths) != 1 or self.headers.get_all('Transfer-Encoding') is not None
                    or not re.fullmatch(r'[0-9]{1,9}', lengths[0])
                    or not 1 <= int(lengths[0]) <= limit):
                self.close_connection = True
                raise AdmissionError(413,'INVALID_REQUEST_SIZE')
            sensitive = ('Authorization','Content-Type','X-AI-Core-Client','X-AI-Core-Wait-Ms',
                         'X-AI-Core-Admission-ID','X-AI-Core-Cancel-Capability',
                         'X-AI-Core-Resident-Only','X-AI-Core-Answer-Reserve-Tokens')
            if any(len(self.headers.get_all(name, [])) > 1 for name in sensitive):
                self.close_connection = True
                raise AdmissionError(422,'INVALID_ADMISSION_HEADERS')
            return int(lengths[0])
        def _admission_read_body(self, length):
            previous_timeout = self.connection.gettimeout()
            try:
                self.connection.settimeout(10)
                raw = self.rfile.read(length)
                if len(raw) != length:
                    raise ValueError('SHORT_BODY')
                return raw
            except (ValueError,OSError) as error:
                self.close_connection = True
                raise ValueError('INVALID_BODY') from error
            finally:
                self.connection.settimeout(previous_timeout)
        def _request_admission(self, client, dispatch_kind):
            ids = self.headers.get_all('X-AI-Core-Admission-ID', [])
            caps = self.headers.get_all('X-AI-Core-Cancel-Capability', [])
            if len(ids) > 1 or len(caps) > 1:
                raise AdmissionError(422, 'INVALID_ADMISSION_HEADERS')
            if ids or caps:
                if self.headers.get_all('X-AI-Core-Client', []) != [client]:
                    raise AdmissionError(422, 'INVALID_ADMISSION_HEADERS')
                if not admission_source_unchanged():
                    raise AdmissionError(503,'ADMISSION_SOURCE_DRIFT')
            return coordinator.register_admission(model, client, ids[0] if ids else None,
                caps[0] if caps else None, transport_lost=lambda: confirmed_client_transport_lost(self.connection),
                dispatch_kind=dispatch_kind)

        def _send(self, status, payload, *, headers=()):
            raw = json.dumps(payload,ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(raw)))
            for key, value in headers:
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(raw)
        def do_GET(self):
            if self.path == '/health':
                self._send(200,{'status':'ok','gate_model':model})
                return
            if not self._auth():
                self._send(401,{'error':{'code':'UNAUTHORIZED'}})
                return
            if self.path == '/internal/source/status':
                # Source fingerprint is computed from the executing file,
                # rather than accepted from an environment variable or PR.
                try:
                    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
                except OSError:
                    self._send(503, {'error': {'code': 'SOURCE_FINGERPRINT_UNAVAILABLE'}})
                    return
                source={'source_sha256':digest,'gate_model':model}
                spec=coordinator.specs[model]
                # Existing authenticated status: only an enabled exact policy
                # can attest the new request path. Legacy/disabled unchanged.
                if 'resident_only_qualification' in spec:
                    try:
                        validate_resident_only_qualification_policy(model,spec)
                    except ValueError:
                        self._send(503,{'error':{'code':'RESIDENT_ONLY_POLICY_UNVERIFIED'}})
                        return
                    source['resident_only_qualification']={
                        'schema':'gace.ai-core.resident-only-qualification/v1',
                        **spec['resident_only_qualification']}
                if self.headers.get('X-AI-Core-Admission-Cancel') == 'v1':
                    if not admission_source_unchanged(digest):
                        self._send(503,{'error':{'code':'ADMISSION_SOURCE_DRIFT'}})
                        return
                    source['admission_cancel'] = coordinator.admission_cancel_challenge()
                self._send(200,source)
                return
            if self.path == '/internal/adapter/status':
                try:self._send(200,coordinator.adapter_receipt_status(model))
                except AdmissionError as error:self._send(error.status,{'error':{'code':error.code}})
                except (OSError,subprocess.TimeoutExpired):self._send(503,{'error':{'code':'ADAPTER_READBACK_UNAVAILABLE'}})
                return
            if self.path == '/internal/training/status':
                try:
                    self._send(200, {**coordinator.training_status(model),
                                     'owner_configured': training_owner is not None})
                except AdmissionError as error:
                    self._send(error.status, {'error': {'code': error.code}})
                except (OSError, subprocess.TimeoutExpired):
                    self._send(503, {'error': {'code': 'TRAINING_STATUS_UNAVAILABLE'}})
                return
            if self.path == '/internal/handoff/status':
                with coordinator.lock:
                    handoff = coordinator.handoff
                    active = dict(coordinator.active)
                    pending = sorted(coordinator.orphaned)
                    summary = None if handoff is None else {
                        'from': handoff['from'], 'to': handoff['to'],
                        'expires': handoff['expires']}
                # Docker inspect can be slow. A monitoring GET must not
                # hold the global lease lock during that readback.
                try:
                    resident = sorted(coordinator.running())
                except AdmissionError as error:
                    self._send(error.status, {'error': {'code': error.code}})
                    return
                except (OSError, subprocess.TimeoutExpired):
                    self._send(503, {'error': {'code': 'STATUS_BACKEND_UNAVAILABLE'}})
                    return
                result = {'resident': resident,
                          'active': active, 'handoff': summary,
                          'recovery_pending': pending}
                self._send(200, result)
                return
            if self.path == '/internal/metrics/status':
                self._send(200, coordinator.metrics_snapshot())
                return
            if self.path == '/internal/resources/status':
                # Authenticated, read-only physical resource accounting. Do
                # not infer available memory from configured model ceilings.
                try:
                    root = parent_cgroup_folder()
                    memory = {name: (root / name).read_text().strip()
                              for name in ('memory.current','memory.high',
                                           'memory.max','memory.swap.current')}
                    cpu_max = (root / 'cpu.max').read_text().strip()
                    # The effective CPU set is a separate live kernel fact;
                    # an 800% quota alone does not prove CPU 8-11 are reserved.
                    try:
                        cpu_set = (root / 'cpuset.cpus.effective').read_text().strip()
                        if not re.fullmatch(r'[0-9,-]{1,256}',cpu_set):
                            cpu_set = None
                    except FileNotFoundError:
                        cpu_set = None
                    cpu_stat = {}
                    for line in (root / 'cpu.stat').read_text().splitlines():
                        fields = line.split()
                        if len(fields) == 2:
                            cpu_stat[fields[0]] = int(fields[1])
                    memory_events = {}
                    for line in (root / 'memory.events').read_text().splitlines():
                        fields = line.split()
                        if len(fields) == 2:
                            memory_events[fields[0]] = int(fields[1])
                    # Pressure Stall Information is part of the parent
                    # cgroup, not an estimated sum of model container limits.
                    pressure = {}
                    for kind in ('cpu', 'memory'):
                        try:
                            pressure[kind] = (root / (kind + '.pressure')).read_text().strip()
                        except FileNotFoundError:
                            pressure[kind] = None
                    with coordinator.lock:
                        active = dict(coordinator.active)
                        queued = len(coordinator.waiters)
                        inflight = len(coordinator.waiter_inflight)
                        transitioning = sorted(coordinator.transitioning)
                        recovery_pending = sorted(coordinator.orphaned)
                    data = {'memory': memory, 'cpu_max': cpu_max,
                            'cpuset_cpus_effective': cpu_set,
                            'cpu_stat': cpu_stat, 'memory_events': memory_events,
                            'pressure': pressure,
                            'active': active, 'queued': queued,
                            'admission_inflight': inflight,
                            'transitioning': transitioning,
                            'recovery_pending': recovery_pending}
                    if coordinator.parent_cpu_shared:
                        data.update({'parent_cpu_shared': True,
                                     'personal_model_resource_profile': coordinator.personal_model_resource_profile,
                                     'shared_parent_profile': coordinator.shared_parent_profile,
                                     'small_model_benchmark_max_requests': coordinator.small_model_benchmark_max_requests,
                                     'small_model_distinct_active_ceiling': min(3,coordinator.max_active),
                                     'max_active': coordinator.max_active,
                                     'max_resident': coordinator.max_loaded})
                except (OSError, ValueError, TypeError):
                    self._send(503, {'error': {'code': 'RESOURCE_READBACK_UNAVAILABLE'}})
                    return
                self._send(200, data)
                return
            if self.path == '/v1/models':
                mid = coordinator.specs[model]['model_id']
                self._send(200,{'object':'list','data':[{'id':mid,'object':'model'}]})
                return
            self._send(404,{'error':{'code':'NOT_FOUND'}})
        def do_POST(self):
            if not self._auth():
                self._send(401,{'error':{'code':'UNAUTHORIZED'}})
                return
            if self.path == '/internal/admission/cancel':
                try:
                    length = self._admission_request_length(512)
                    if self._admission_enabled():
                        raise AdmissionError(422,'INVALID_ADMISSION_HEADERS')
                    raw = self._admission_read_body(length)
                    body = strict_provider_json(raw.decode('utf-8'))
                    clients = self.headers.get_all('X-AI-Core-Client', [])
                    if (not isinstance(body,dict) or set(body) != {'admission_id','cancel_capability'}
                            or len(clients) != 1 or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._:-]{0,63}',clients[0])):
                        raise AdmissionError(422,'INVALID_ADMISSION_CANCEL_REQUEST')
                    self._send(200,coordinator.cancel_admission(model,clients[0],body['admission_id'],body['cancel_capability']))
                except AdmissionError as error:
                    self._send(error.status,{'error':{'code':error.code}})
                except (ValueError,UnicodeError,TypeError,TimeoutError):
                    self._send(400,{'error':{'code':'BAD_REQUEST'}})
                return
            if self.path == '/v1/chat/completions/input_tokens':
                # Read-only preflight for the local MiMo harness. The
                # measurement is performed under the same model lease and by
                # the same native llama.cpp tokenizer path as generation; the
                # harness therefore never guesses from characters or spends a
                # generation just to discover that the context is full.
                client = self.headers.get('X-AI-Core-Client')
                native_direct = native_direct_profile_enabled(coordinator.specs[model], model)
                if model in PERSONAL_NATIVE_MODELS:
                    if not native_direct or client != 'debug-ai':
                        self._send(403, {'error': {'code': 'NATIVE_DIRECT_API_NOT_ADMITTED'}})
                        return
                elif client != 'mimo-harness' and not (model == 'mimo9b' and client == 'debug-ai'
                        and coordinator.specs[model].get('native_direct_api') is True):
                    self._send(403, {'error': {'code': 'MIMO_HARNESS_CLIENT_REQUIRED'}})
                    return
                # Validation can fail before admission; preserve an ordinary
                # structured error rather than accessing an unbound diagnostic.
                diagnostic = {}
                support_receipt = None
                admission = None
                try:
                    opted_in = self._admission_enabled()
                    length = (self._admission_request_length(MAX_REQUEST_BYTES) if opted_in
                              else int(self.headers.get('Content-Length', '-1')))
                    if not 1 <= length <= MAX_REQUEST_BYTES:
                        raise AdmissionError(413, 'INVALID_REQUEST_SIZE')
                    # This endpoint is already restricted to admitted native
                    # callers. Never allow duplicate caller fields to silently
                    # choose a different budget, phase, or original binding.
                    raw = self._admission_read_body(length) if opted_in else self.rfile.read(length)
                    obj = strict_provider_json(raw.decode('utf-8'))
                    if not isinstance(obj, dict) or obj.get('stream', False) is not False:
                        raise AdmissionError(422, 'MIMO_HARNESS_PREFLIGHT_INVALID')
                    target_id = coordinator.specs[model]['model_id']
                    if obj.get('model') not in (target_id, model + '/' + target_id):
                        raise AdmissionError(422, 'WRONG_MODEL_FOR_ENDPOINT')
                    # Match the canonical model forwarded by generation; all
                    # template, Tool schema and reasoning options stay intact.
                    obj['model'] = target_id
                    resident_header=self.headers.get('X-AI-Core-Resident-Only')
                    resident_receipt=None
                    if resident_header is not None:
                        resident_wait=self.headers.get('X-AI-Core-Wait-Ms','0')
                        if not re.fullmatch(r'[0-9]{1,5}',resident_wait) or int(resident_wait)>30000:
                            raise AdmissionError(422,'INVALID_WAIT_DEADLINE')
                        resident_receipt=resident_only_qualification_request(coordinator.specs[model],model,client,obj,resident_header,int(resident_wait),preflight=True)
                    assert_personal_dasd_on_demand(coordinator,model,client,obj)
                    cove_state = prepare_independent_cove(coordinator.specs[model],model,client,obj)
                    reflection_state = prepare_reflection(coordinator.specs[model],model,client,obj)
                    continuation_state = prepare_model_local_continuation(coordinator.specs[model],model,client,obj)
                    support_receipt = prepare_inference_support(coordinator.specs[model], model, client, obj,
                        self.headers.get('X-AI-Core-Answer-Reserve-Tokens'),
                        reflection_analysis=reflection_state['analysis'] if reflection_state is not None else None)
                    if support_receipt is None and model == 'mimo9b' and client == 'debug-ai':
                        raise AdmissionError(403, 'INFERENCE_SUPPORT_REQUIRED')
                    if native_direct and support_receipt is None:
                        validate_native_direct_payload(model, obj, self.headers.get('X-AI-Core-Answer-Reserve-Tokens'))
                    elif support_receipt is None and model=='mimo9b' and client=='mimo-harness':
                        # Existing Harness owns its explicit continuation budget;
                        # do not require a new reserve header, but protect the
                        # same canonical capacity before native tokenization.
                        validate_native_direct_payload(model,obj,None,harness_owned_reserve=True)
                    wait_raw = self.headers.get('X-AI-Core-Wait-Ms', '0')
                    if not re.fullmatch(r'[0-9]{1,5}', wait_raw) or int(wait_raw) > 30000:
                        raise AdmissionError(422, 'INVALID_WAIT_DEADLINE')
                    correlation_id = self.headers.get('X-AI-Core-Correlation-ID')
                    if isinstance(correlation_id, str) and re.fullmatch(r'[A-Za-z0-9_-]{1,64}', correlation_id):
                        diagnostic['correlation_id'] = correlation_id
                    admission = self._request_admission(client,'TOKEN_PREFLIGHT')
                    with coordinator.lease(model, wait_seconds=int(wait_raw) / 1000,
                                           client=client,admission=admission,**({'resident_only':True} if resident_receipt is not None else {})) as spec:
                        coordinator.begin_admission_dispatch(admission)
                        if continuation_state is not None:
                            context,effective=model_local_continuation_budget(spec,obj,continuation_state,diagnostic)
                        else:
                            context, effective = local_chat_token_budget(
                                spec, obj, diagnostic=diagnostic)
                        # Common support selects an exact thinking/answer
                        # allocation, not the legacy partial-fit diagnostic.
                        # Refuse before generation if the full reserve is
                        # unavailable, even when some output would fit.
                        if support_receipt is not None and effective != obj['max_tokens']:
                            diagnostic['failure_kind']='context_budget'
                            raise AdmissionError(422,'LOCAL_CHAT_CONTEXT_INSUFFICIENT')
                    available = context - diagnostic['input_tokens'] - 32
                    self._send(200, {
                        'object': 'chat.completion.input_tokens',
                        'model': target_id,
                        'context_tokens': context,
                        'input_tokens': diagnostic['input_tokens'],
                        'output_tokens_available': available,
                        'requested_max_tokens': obj['max_tokens'],
                        'effective_max_tokens': effective,
                        'margin_tokens': 32,
                        **({'ai_core_resident_only':resident_receipt} if resident_receipt is not None else {}),
                        **({'ai_core_inference':finish_inference_support(support_receipt,diagnostic)} if support_receipt is not None else {}),
                        **({'ai_core_cove':{'schema':COVE_SCHEMA,'question_sha256':cove_state['question_sha256'],
                             'draft_sha256':cove_state['draft_sha256'],'dispatch_status':'NOT_EXECUTED'}} if cove_state is not None else {}),
                        **({'ai_core_reflection':{'schema':REFLECTION_SCHEMA,'phase':reflection_state['phase'],
                             'question_sha256':reflection_state['question_sha256'],'draft_sha256':reflection_state['draft_sha256'],
                             'critique_sha256':reflection_state['critique_sha256'],'dispatch_status':'NOT_EXECUTED'}} if reflection_state is not None else {}),
                        **({'ai_core_continuation':continuation_state['receipt']} if continuation_state is not None else {}),
                    },headers=context_owner_capacity_headers(diagnostic))
                except AdmissionError as error:
                    payload = {'error': {'code': error.code}}
                    if error.code == 'ADMISSION_CANCELLED_BEFORE_DISPATCH':
                        payload['admission_cancel']={'schema': ADMISSION_CANCEL_SCHEMA, 'dispatch_kind':'TOKEN_PREFLIGHT',
                                                     'dispatch_status':'NOT_STARTED'}
                    refusal_headers = ()
                    if diagnostic and error.code == 'LOCAL_CHAT_CONTEXT_INSUFFICIENT':
                        payload['token_budget'] = {key:diagnostic[key] for key in ('context_tokens','input_tokens','requested_max_tokens','effective_max_tokens') if key in diagnostic}
                        if support_receipt is not None:
                            capacity=exact_context_refusal_capacity(diagnostic)
                            if capacity is not None:
                                payload['context_capacity']=capacity
                                refusal_headers=exact_context_refusal_headers(support_receipt,diagnostic)
                    refusal_headers += context_owner_capacity_headers(diagnostic)
                    if diagnostic:
                        payload['failure'] = {key: value for key, value in diagnostic.items()
                                              if key in ('stage', 'operation', 'upstream_status',
                                                         'failure_kind', 'exception_type', 'correlation_id',
                                                         'fallback') and value is not None}
                    if error.code == 'ADMISSION_CANCELLED_BEFORE_DISPATCH':
                        if admission is not None and admission['cancel_reason'] == 'CONFIRMED_TRANSPORT_LOST':
                            self.close_connection = True
                        else:
                            try:
                                self._send(error.status,payload,headers=refusal_headers)
                            except OSError:
                                self.close_connection = True
                    else:
                        self._send(error.status, payload, headers=refusal_headers)
                except (ValueError, UnicodeDecodeError, TypeError, KeyError):
                    self._send(400, {'error': {'code': 'BAD_REQUEST'}})
                finally:
                    coordinator.finish_admission(admission)
                return
            if self.path == '/internal/decision/qualify':
                callback=getattr(training_owner,'decision_qualify',None)
                if model!='qwen35':
                    self._send(404,{'error':{'code':'NOT_FOUND'}})
                    return
                if not callable(callback):
                    self._send(503,{'error':{'code':'DECISION_OWNER_NOT_CONFIGURED'}})
                    return
                try:
                    raw_len=self.headers.get('Content-Length','')
                    if self.headers.get('Transfer-Encoding') or not raw_len.isascii() or not raw_len.isdecimal() or not 1<=int(raw_len)<=8192:
                        raise AdmissionError(413,'INVALID_REQUEST_SIZE')
                    self.connection.settimeout(10)
                    raw=self.rfile.read(int(raw_len))
                    if len(raw)!=int(raw_len):raise ValueError('SHORT_BODY')
                    decoded=raw.decode('utf-8')
                    if not isinstance(json.loads(decoded),dict):raise ValueError('BAD_REQUEST')
                    self._send(200,callback(decoded))
                except AdmissionError as error:
                    self._send(error.status,{'error':{'code':error.code}})
                except (ValueError,UnicodeError,TypeError):
                    self._send(400,{'error':{'code':'BAD_REQUEST'}})
                except Exception:
                    self._send(503,{'error':{'code':'DECISION_QUALIFICATION_UNAVAILABLE'}})
                return
            if self.path in ('/internal/training/start','/internal/training/stop','/internal/training/recovery'):
                if training_owner is None:
                    self._send(503,{'error':{'code':'TRAINING_CONTROL_OWNER_NOT_CONNECTED'}})
                    return
                try:
                    raw_len=self.headers.get('Content-Length','')
                    if self.headers.get('Transfer-Encoding') or not raw_len.isascii() or not raw_len.isdecimal() or not 1<=int(raw_len)<=4096:
                        raise AdmissionError(413,'INVALID_REQUEST_SIZE')
                    self.connection.settimeout(8)
                    raw=self.rfile.read(int(raw_len))
                    if len(raw)!=int(raw_len):raise ValueError('SHORT_BODY')
                    obj=json.loads(raw.decode('utf-8'))
                    result=training_owner.execute(self.path.rsplit('/',1)[1],model,obj)
                    self._send(202,result)
                except AdmissionError as error:
                    self._send(error.status,{'error':{'code':error.code}})
                except (ValueError,UnicodeError,TypeError):
                    self._send(400,{'error':{'code':'BAD_REQUEST'}})
                except Exception as error:
                    # A separately imported owner may use the same typed
                    # AdmissionError from the package. Never expose raw text.
                    code=getattr(error,'code',None)
                    status=getattr(error,'status',None)
                    if type(status) is int and 400<=status<=599 and isinstance(code,str) and re.fullmatch(r'[A-Z0-9_]{1,100}',code):
                        self._send(status,{'error':{'code':code}})
                    else:self._send(503,{'error':{'code':'TRAINING_CONTROL_OUTCOME_UNKNOWN'}})
                return
            if self.path in ('/internal/handoff/begin', '/internal/handoff/complete',
                             '/internal/handoff/abort'):
                try:
                    length = int(self.headers.get('Content-Length', '-1'))
                    if not 1 <= length <= 4096:
                        raise AdmissionError(413, 'INVALID_REQUEST_SIZE')
                    data = json.loads(self.rfile.read(length).decode('utf-8'))
                    if not isinstance(data, dict):
                        raise AdmissionError(422, 'INVALID_HANDOFF_REQUEST')
                    if self.path == '/internal/handoff/begin':
                        result = coordinator.handoff_begin(
                            model, data.get('target'), data.get('owner'),
                            data.get('ttl', 120))
                        self._send(200, result)
                    else:
                        ticket = data.get('ticket')
                        if not isinstance(ticket, str) or not ticket:
                            raise AdmissionError(422, 'HANDOFF_TICKET_REQUIRED')
                        coordinator.handoff_finish(
                            data.get('owner'),
                            completed=self.path.endswith('/complete'),
                            ticket=ticket)
                        self._send(200, {'handoff': 'finished'})
                except AdmissionError as error:
                    self._send(error.status, {'error': {'code': error.code}})
                except (ValueError, UnicodeDecodeError, TypeError):
                    self._send(400, {'error': {'code': 'BAD_REQUEST'}})
                return
            if self.path != '/v1/chat/completions':
                self._send(404,{'error':{'code':'NOT_FOUND'}})
                return
            metric_started = time.monotonic()
            metric_model = model
            metric_success = False
            metric_first_token_ms = None
            metric_output_tokens = None
            provider_metrics = {}
            lane_observation = None
            cache_observation = None
            local_token_diagnostic = {}
            support_receipt = None
            nonstream_response = None
            nonstream_headers_started = False
            stream_terminal = None
            terminal_native_failure_code = None
            admission = None
            generation_transport_started = False
            generation_terminal_observed = False
            generation_outcome_unknown = False
            generation_timeout_error = None
            generation_timeout_phase = None
            scout_correlation = None
            scout_attempt = None
            scout_http_status = None
            scout_response_write_completed = False
            scout_terminal_error = None
            scout_timeout_phase = None
            # This strengthens only the admitted native Personal/Harness
            # routes. Legacy compatibility callers retain their old behavior.
            guard_uncertain_generation = False
            try:
                opted_in = self._admission_enabled()
                length = (self._admission_request_length(MAX_REQUEST_BYTES) if opted_in
                          else int(self.headers.get('Content-Length','-1')))
                if length < 1 or length > MAX_REQUEST_BYTES:
                    raise AdmissionError(413,'INVALID_REQUEST_SIZE')
                client = self.headers.get('X-AI-Core-Client', 'default')
                # Match the existing native generation ownership routes. Parse
                # their exact request once, with the same JSON ambiguity guard
                # used for provider receipts. Legacy callers remain unchanged.
                native_request = ((model == 'mimo9b' and client == 'mimo-harness')
                    or (client == 'debug-ai' and model in INFERENCE_SUPPORT_MODELS
                        and coordinator.specs[model].get('native_direct_api') is True))
                parse_request = strict_provider_json if native_request or opted_in else json.loads
                raw_request = self._admission_read_body(length) if opted_in else self.rfile.read(length)
                obj = parse_request(raw_request.decode('utf-8'))
                if not isinstance(obj,dict) or not isinstance(obj.get('stream',False),bool):
                    raise AdmissionError(422,'INVALID_STREAM_FLAG')
                target_id = coordinator.specs[model]['model_id']
                if obj.get('model') not in (target_id,model+'/'+target_id):
                    raise AdmissionError(422,'WRONG_MODEL_FOR_ENDPOINT')
                if model in ('qwen35','coder') and 'lora' in obj:
                    raise AdmissionError(422,'ADAPTER_OVERRIDE_NOT_AUTHORIZED')
                obj['model'] = target_id
                metric_model = model
                body = json.dumps(obj,ensure_ascii=False).encode('utf-8')
                stream_headers_sent = False
                wait_raw = self.headers.get('X-AI-Core-Wait-Ms', '0')
                if not re.fullmatch(r'[0-9]{1,5}', wait_raw):
                    raise AdmissionError(422, 'INVALID_WAIT_DEADLINE')
                wait_ms = int(wait_raw)
                if wait_ms > 30000:
                    raise AdmissionError(422, 'INVALID_WAIT_DEADLINE')
                resident_receipt=resident_only_qualification_request(coordinator.specs[model],model,client,obj,self.headers.get('X-AI-Core-Resident-Only'),wait_ms,preflight=False)
                assert_personal_dasd_on_demand(coordinator,model,client,obj)
                # In the owner-enabled personal resource profile the specialist
                # generation route must have the same registered owner/client
                # admission as its native input-token preflight. Otherwise a
                # legacy fallback bypasses that physical budget and terminal
                # accounting simply by changing the routing label. This is
                # route consistency, not an independent authentication claim.
                if (coordinator.personal_model_resource_profile and model in ('deepseek4b','qwen38')
                        and (client != 'debug-ai' or not native_direct_profile_enabled(coordinator.specs[model],model))):
                    raise AdmissionError(403,'NATIVE_DIRECT_API_NOT_ADMITTED')
                native_direct = client == 'debug-ai' and native_direct_profile_enabled(coordinator.specs[model], model)
                native_mimo = client == 'mimo-harness' and model == 'mimo9b'
                cove_state = prepare_independent_cove(coordinator.specs[model],model,client,obj)
                reflection_state = prepare_reflection(coordinator.specs[model],model,client,obj)
                continuation_state = prepare_model_local_continuation(coordinator.specs[model],model,client,obj)
                support_receipt = prepare_inference_support(coordinator.specs[model],model,client,obj,
                    self.headers.get('X-AI-Core-Answer-Reserve-Tokens'),
                    reflection_analysis=reflection_state['analysis'] if reflection_state is not None else None)
                if support_receipt is not None:
                    body = json.dumps(obj,ensure_ascii=False).encode('utf-8')
                elif native_direct:
                    validate_native_direct_payload(model, obj, self.headers.get('X-AI-Core-Answer-Reserve-Tokens'))
                elif native_mimo:
                    validate_native_direct_payload(model,obj,None,harness_owned_reserve=True)
                guard_uncertain_generation = native_direct or native_mimo or support_receipt is not None
                inference_identity = {}
                expected_binding = self.headers.get('X-AI-Core-Expected-Weight-Binding')
                if expected_binding is not None and (model not in ('qwen35','coder') or not re.fullmatch(r'[a-f0-9]{64}',expected_binding)):
                    raise AdmissionError(422,'INVALID_EXPECTED_WEIGHT_BINDING')
                scout_correlation = scout_correlation_header(self.headers,model,client,support_receipt)
                if scout_correlation is not None:
                    try:
                        scout_attempt = secrets.token_hex(16)
                    except Exception:
                        scout_correlation = None
                log_scout_correlation(scout_correlation,scout_attempt,'REQUEST_VALIDATED',metric_started,stream=obj.get('stream',False))
                admission = self._request_admission(client,'GENERATION_POST')
                with coordinator.lease(model, wait_seconds=wait_ms / 1000, client=client, inference_identity=inference_identity,admission=admission,**({'resident_only':True} if resident_receipt is not None else {})) as spec:
                    log_scout_correlation(scout_correlation,scout_attempt,'LEASE_ENTERED',metric_started)
                    if expected_binding is not None and inference_identity.get('binding_digest') != expected_binding:
                        raise AdmissionError(409,'INFERENCE_WEIGHT_BINDING_MISMATCH')
                    coordinator.check_admission(admission)
                    practice_budget = None
                    local_budget = None
                    if client == 'student-practice' and model in ('qwen35','coder') and obj.get('max_tokens') == 8192:
                        if obj.get('stream',False):
                            raise AdmissionError(422,'STUDENT_PRACTICE_STREAM_NOT_SUPPORTED')
                        practice_budget = student_practice_token_budget(spec, obj)
                        obj['max_tokens'] = practice_budget[1]
                        body = json.dumps(obj,ensure_ascii=False).encode('utf-8')
                    elif native_direct or native_mimo or support_receipt is not None:
                        # Recompute the exact body under the actual generation
                        # lease. No silent clamp into a smaller thinking/answer
                        # allocation when the bound physical context changed.
                        if continuation_state is not None:
                            local_budget=model_local_continuation_budget(spec,obj,continuation_state,local_token_diagnostic)
                        else:
                            local_budget = local_chat_token_budget(spec, obj, diagnostic=local_token_diagnostic)
                        if local_budget[1] != obj['max_tokens']:
                            raise AdmissionError(422, 'LOCAL_CHAT_CONTEXT_INSUFFICIENT')
                        finish_inference_support(support_receipt,local_token_diagnostic)
                        # A configured route is not verified weight bytes.
                        inference_identity.update({'schema':'gace.ai-core.inference-weight/v1',
                            'gate_model':model,'model_id':target_id,'status':'NOT_VERIFIED'})
                    elif (client == 'debug-ai' and model in ('qwen35','coder')
                          and type(obj.get('max_tokens')) is int and obj['max_tokens'] > 0):
                        local_budget = local_chat_token_budget(spec, obj, diagnostic=local_token_diagnostic)
                        obj['max_tokens'] = local_budget[1]
                        body = json.dumps(obj,ensure_ascii=False).encode('utf-8')
                    lane_read = getattr(coordinator.driver,'lane_resource_observation',None)
                    # Interval covers native generation only, excludes native
                    # preflight and cold load. No additional Docker inspect.
                    lane_before = lane_read(spec) if guard_uncertain_generation and callable(lane_read) else None
                    conn = backend_http_connection(spec, timeout=600, upstream=True)
                    try:
                        # After beginning this write, a transport exception
                        # cannot prove that the backend did not receive it.
                        coordinator.begin_admission_dispatch(admission)
                        generation_transport_started = True
                        log_scout_correlation(scout_correlation,scout_attempt,'BACKEND_DISPATCH_ATTEMPTED',metric_started)
                        try:
                            conn.request('POST','/v1/chat/completions',body=body,
                                         headers={'Content-Type':'application/json'})
                        except TimeoutError as error:
                            # request() can include connect and send. This is
                            # only the observed transport call, not proof of
                            # prefill, model execution or non-dispatch.
                            generation_timeout_error = error
                            generation_timeout_phase = 'REQUEST_DISPATCH'
                            raise
                        try:
                            response = conn.getresponse()
                        except TimeoutError as error:
                            generation_timeout_error = error
                            generation_timeout_phase = 'RESPONSE_HEADERS'
                            raise
                        log_scout_correlation(scout_correlation,scout_attempt,'BACKEND_HEADERS_OBSERVED',metric_started,
                                              status=response.status)
                        # The streaming non-200 path already validates its
                        # strict explicit rejection receipt and preserves its
                        # established error classification.
                        if guard_uncertain_generation and (not obj.get('stream',False)
                                                          or response.status == 200):
                            validate_native_generation_framing(response)
                        if obj.get('stream',False):
                            if response.status != 200 or not response.getheader('Content-Type','').lower().startswith('text/event-stream'):
                                # An explicit complete native 4xx error is
                                # terminal HTTP transport just as on nonstream
                                # requests. Keep the existing sanitized error;
                                # all other pre-SSE failures retain recovery.
                                if guard_uncertain_generation and native_stream_http_rejection_terminal(response):
                                    generation_terminal_observed = True
                                raise AdmissionError(502,'UPSTREAM_STREAM_CONTRACT_INVALID')
                            declared_stream_length = response.getheader('Content-Length',None)
                            if declared_stream_length is not None:
                                try:
                                    declared_stream_length = int(declared_stream_length)
                                except (ValueError,TypeError) as error:
                                    raise AdmissionError(502,'UPSTREAM_HTTP_FRAMING_INVALID') from error
                                if declared_stream_length < 0:
                                    raise AdmissionError(502,'UPSTREAM_HTTP_FRAMING_INVALID')
                            # Keep the shared model lease for all upstream SSE
                            # reads and nonterminal events, including disconnect.
                            # Mark commitment before writing any HTTP headers.
                            stream_headers_sent = True
                            scout_http_status = 200
                            self.send_response(200)
                            self.send_header('Content-Type','text/event-stream')
                            if inference_identity:
                                self.send_header('X-AI-Core-Weight-Identity',json.dumps(inference_identity,separators=(',',':'),ensure_ascii=True))
                            if local_budget is not None:
                                self.send_header('X-AI-Core-Local-Token-Budget',json.dumps({'context_tokens':local_budget[0],'effective_max_tokens':local_budget[1]},separators=(',',':')))
                                for key,value in context_owner_capacity_headers(local_token_diagnostic):
                                    self.send_header(key,value)
                            if support_receipt is not None:
                                self.send_header('X-AI-Core-Inference-Support',json.dumps(support_receipt,separators=(',',':'),ensure_ascii=True))
                                if model == 'mimo9b':
                                    self.send_header('X-AI-Core-Inference-Audit',json.dumps(inference_audit_receipt(obj,streaming=True),separators=(',',':'),ensure_ascii=True))
                            if resident_receipt is not None:
                                self.send_header('X-AI-Core-Resident-Only',json.dumps(resident_receipt,separators=(',',':')))
                            self.send_header('Cache-Control','no-cache')
                            self.send_header('Connection','close')
                            self.end_headers()
                            self.close_connection = True
                            # Do not publish [DONE] until upstream reaches EOF
                            # and the existing coordinator lease is released.
                            # An error after a terminal marker must never look
                            # like a successful OpenAI-compatible completion.
                            total = 0
                            done = False
                            terminal_event = b''
                            pending_sse_event = b''
                            stream_error = None
                            stream_failure_kind = None
                            native_stream_failure = None
                            terminal_metrics = NativeTerminalMetrics() if guard_uncertain_generation else None
                            while True:
                                try:
                                    chunk = response.read1(8192)
                                except (OSError, TimeoutError, ValueError,
                                        UpstreamHTTPException) as error:
                                    stream_error = 'UPSTREAM_STREAM_INTERRUPTED'
                                    if isinstance(error,TimeoutError):
                                        stream_failure_kind = 'UPSTREAM_TIMEOUT'
                                    break
                                if not chunk:
                                    break
                                total += len(chunk)
                                if total > MAX_RESPONSE_BYTES:
                                    stream_error = 'UPSTREAM_STREAM_TOO_LARGE'
                                    break
                                pending_sse_event += chunk
                                # Forward only complete events. Support both
                                # LF and CRLF and boundaries split across reads.
                                while True:
                                    ends = [(pos, size) for sep, size in
                                            ((b'\n\n', 2), (b'\r\n\r\n', 4))
                                            if (pos := pending_sse_event.find(sep)) >= 0]
                                    if not ends:
                                        break
                                    pos, size = min(ends)
                                    event = pending_sse_event[:pos + size]
                                    pending_sse_event = pending_sse_event[pos + size:]
                                    if done:
                                        stream_error = 'UPSTREAM_STREAM_AFTER_DONE'
                                        break
                                    lines = event.replace(b'\r\n', b'\n').split(b'\n')
                                    data_lines = [line for line in lines
                                                  if line.startswith(b'data:')]
                                    # An explicit provider error is not a completed
                                    # inference, even if the provider later emits [DONE].
                                    # Never expose backend error details or later deltas.
                                    # Drain the bounded transport to distinguish a known
                                    # terminal failure from an unknown occupied slot.
                                    if guard_uncertain_generation and any(
                                            line.startswith(b'event:') and line[6:].strip() == b'error'
                                            for line in lines):
                                        native_stream_failure = native_stream_failure or 'UPSTREAM_STREAM_PROVIDER_ERROR'
                                        terminal_metrics.invalidate()
                                        continue
                                    if guard_uncertain_generation:
                                        # SSE defines one event payload from all data
                                        # fields, joined by LF; remove at most one
                                        # optional leading space per field. Legacy
                                        # compatibility streams remain byte-identical.
                                        native_data_fields = [line[5:] if line.startswith(b'data:') else b''
                                                              for line in lines if line.startswith(b'data:') or line == b'data']
                                        native_data = b'\n'.join(part[1:] if part.startswith(b' ') else part
                                                                  for part in native_data_fields)
                                        is_done = native_data == b'[DONE]'
                                        data_payloads = [native_data] if native_data_fields else []
                                    else:
                                        is_done = data_lines == [b'data: [DONE]']
                                        data_payloads = [line[5:].strip() for line in data_lines]
                                    if is_done:
                                        done = True
                                        # Native success is the Gate's terminal
                                        # transport marker, not upstream SSE
                                        # routing metadata. Consumer terminal
                                        # observers require one standalone
                                        # marker. Preserve existing standalone
                                        # wire forms and legacy compatibility.
                                        terminal_event = (b'data: [DONE]\n\n'
                                            if guard_uncertain_generation and event not in (
                                                b'data: [DONE]\n\n', b'data:[DONE]\n\n',
                                                b'data: [DONE]\r\n\r\n', b'data:[DONE]\r\n\r\n')
                                            else event)
                                    elif native_stream_failure:
                                        continue
                                    else:
                                        for data_payload in data_payloads:
                                            try:
                                                payload = (strict_provider_json(data_payload) if guard_uncertain_generation
                                                           else json.loads(data_payload))
                                            except (ValueError, TypeError):
                                                if terminal_metrics is not None:
                                                    terminal_metrics.invalidate()
                                                    native_stream_failure = 'UPSTREAM_STREAM_EVENT_INVALID'
                                                    break
                                                continue
                                            if not isinstance(payload,dict):
                                                if terminal_metrics is not None:
                                                    terminal_metrics.invalidate()
                                                    native_stream_failure = 'UPSTREAM_STREAM_EVENT_INVALID'
                                                    break
                                                continue
                                            if guard_uncertain_generation and payload.get('error') is not None:
                                                native_stream_failure = 'UPSTREAM_STREAM_PROVIDER_ERROR'
                                                terminal_metrics.invalidate()
                                                break
                                            if guard_uncertain_generation:
                                                # One admitted completion: usage-only chunks
                                                # may have an empty choices list; valid older
                                                # chunks may omit index. Explicit extra choices
                                                # or a nonzero/noninteger completion index violate
                                                # that bound. Drain to establish transport outcome
                                                # and suppress this and subsequent provider deltas.
                                                if not native_completion_choices_valid(payload,streaming=True):
                                                    native_stream_failure = 'UPSTREAM_STREAM_EVENT_INVALID'
                                                    terminal_metrics.invalidate()
                                                    break
                                            # For successful events preserve wire; record
                                            # only numeric facts, never raw model output.
                                            content, generated = observed_stream_token_kinds(payload)
                                            elapsed = int((time.monotonic()-metric_started)*1000)
                                            if content and metric_first_token_ms is None:
                                                metric_first_token_ms = elapsed
                                            if generated and 'first_generation_ms' not in provider_metrics:
                                                provider_metrics['first_generation_ms'] = elapsed
                                            if terminal_metrics is not None:
                                                terminal_metrics.observe(payload,generated=generated)
                                            else:
                                                provider_metrics.update(observed_provider_metrics(payload))
                                            if guard_uncertain_generation and local_budget is not None:
                                                # Every admitted native route owns this exact
                                                # reserve, including the bare Harness request.
                                                # Budget refusal must retain independent raw count
                                                # checks even if total/cached metrics contradict.
                                                observed_prompt,observed_output=provider_usage_counts(payload)
                                                if ((type(observed_prompt) is int and observed_prompt + local_budget[1] + 32 > local_budget[0])
                                                        or (type(observed_output) is int and observed_output > local_budget[1])):
                                                    stream_error = 'LOCAL_CHAT_TOKEN_USAGE_MISMATCH'
                                                    break
                                        if stream_error:
                                            break
                                        if native_stream_failure:
                                            continue
                                        self.wfile.write(event)
                                        self.wfile.flush()
                                if stream_error:
                                    break
                                if done and pending_sse_event.strip():
                                    stream_error = 'UPSTREAM_STREAM_AFTER_DONE'
                                    break
                            if (declared_stream_length is not None and total != declared_stream_length
                                    and stream_error is None):
                                stream_error = 'UPSTREAM_STREAM_INCOMPLETE'
                            if stream_error or not done or pending_sse_event.strip():
                                code = stream_error or 'UPSTREAM_STREAM_INCOMPLETE'
                                scout_terminal_error = code
                                if stream_failure_kind == 'UPSTREAM_TIMEOUT':
                                    scout_timeout_phase = 'SSE_BODY'
                                error_payload = {'error': {'code': code}}
                                if guard_uncertain_generation:
                                    error_payload.update(generation_outcome='UNKNOWN',backend_slot_status='RECOVERY_PENDING')
                                    if stream_failure_kind is not None:
                                        error_payload['transport_failure_kind']=stream_failure_kind
                                        error_payload['transport_failure_phase']='SSE_BODY'
                                stream_terminal = (('\n\nevent: error\ndata: ' +
                                    json.dumps(error_payload) +
                                    '\n\n').encode('utf-8'), False)
                            elif native_stream_failure:
                                generation_terminal_observed = True
                                # The transport is terminal, but the Gate lease
                                # is still held. Defer the release receipt until
                                # the existing coordinator context exits normally.
                                terminal_native_failure_code = native_stream_failure
                            else:
                                generation_terminal_observed = True
                                if terminal_metrics is not None:
                                    provider_metrics.update(terminal_metrics.snapshot())
                                if guard_uncertain_generation:
                                    cache_observation=native_cache_observation(obj.get('cache_prompt'),local_token_diagnostic.get('input_tokens'),provider_metrics)
                                stream_terminal = (terminal_event, True)
                        else:
                            # An invalid upstream framing header is a backend
                            # protocol failure, never a bad client request.
                            declared_length = response.getheader('Content-Length')
                            if declared_length is not None:
                                try:
                                    declared_length = int(declared_length)
                                except (ValueError, TypeError) as error:
                                    raise AdmissionError(502,'UPSTREAM_HTTP_FRAMING_INVALID') from error
                                if declared_length < 0:
                                    raise AdmissionError(502,'UPSTREAM_HTTP_FRAMING_INVALID')
                                if declared_length > MAX_RESPONSE_BYTES:
                                    raise AdmissionError(502,'UPSTREAM_RESPONSE_TOO_LARGE')
                            try:
                                upstream = response.read(MAX_RESPONSE_BYTES+1)
                            except TimeoutError as error:
                                generation_timeout_error = error
                                generation_timeout_phase = 'RESPONSE_BODY'
                                raise
                            if len(upstream) > MAX_RESPONSE_BYTES:
                                raise AdmissionError(502,'UPSTREAM_RESPONSE_TOO_LARGE')
                            # HTTPResponse.read(amt) may return EOF early without
                            # raising IncompleteRead. Valid JSON alone cannot
                            # prove a terminal response when framing was cut.
                            if declared_length is not None and len(upstream) != declared_length:
                                raise AdmissionError(502,'UPSTREAM_HTTP_FRAMING_INCOMPLETE')
                            generation_terminal_observed = True
                            # Do not turn a backend's malformed or truncated
                            # body into a successful OpenAI-compatible reply.
                            # Validate while the lease is still held, before
                            # emitting the client response headers.
                            if not response.getheader('Content-Type','').lower().split(';',1)[0].strip() == 'application/json':
                                raise AdmissionError(502,'UPSTREAM_JSON_CONTRACT_INVALID')
                            try:
                                decoded = (strict_provider_json(upstream.decode('utf-8')) if guard_uncertain_generation
                                           else json.loads(upstream.decode('utf-8')))
                            except (ValueError, UnicodeDecodeError) as error:
                                raise AdmissionError(502,'UPSTREAM_JSON_CONTRACT_INVALID') from error
                            if not isinstance(decoded,dict):
                                raise AdmissionError(502,'UPSTREAM_JSON_CONTRACT_INVALID')
                            # A syntactically valid JSON error or empty object
                            # cannot masquerade as successful inference.
                            if response.status == 200 and (
                                    # An explicit provider error cannot be an
                                    # admitted native answer just because a
                                    # plausible choice is also present. The
                                    # complete HTTP body is terminal; refuse
                                    # before phase observations or raw output,
                                    # and preserve legacy caller behavior.
                                    (guard_uncertain_generation and decoded.get('error') is not None)
                                    or not isinstance(decoded.get('choices'),list)
                                    or not decoded['choices']
                                    # Native admission authorizes exactly one
                                    # completion (n absent or n=1). A complete
                                    # response with multiple choices violates
                                    # that bound even with valid usage counters.
                                    or (guard_uncertain_generation and not native_completion_choices_valid(decoded,streaming=False))
                                    or not all(isinstance(choice,dict)
                                               for choice in decoded['choices'])):
                                raise AdmissionError(502,'UPSTREAM_COMPLETION_CONTRACT_INVALID')
                            if response.status == 200 and (practice_budget is not None or local_budget is not None):
                                usage = decoded.get('usage')
                                pt = usage.get('prompt_tokens') if isinstance(usage,dict) else None
                                ct = usage.get('completion_tokens') if isinstance(usage,dict) else None
                                context, limit = practice_budget if practice_budget is not None else local_budget
                                if (type(pt) is not int or type(ct) is not int or pt < 1 or ct < 1
                                        or pt + limit + (32 if guard_uncertain_generation else 0) > context or ct > limit):
                                    raise AdmissionError(502,'STUDENT_PRACTICE_TOKEN_USAGE_MISMATCH' if practice_budget is not None else 'LOCAL_CHAT_TOKEN_USAGE_MISMATCH')
                            # Local DQ needs to distinguish a backend rejection from a
                            # Gate admission/validation failure without exposing raw
                            # backend diagnostics or treating a rejection as retryable.
                            if ((native_direct or native_mimo or support_receipt is not None or (client == 'debug-ai' and model in ('qwen35','coder')))
                                    and 400 <= response.status <= 599):
                                raise AdmissionError(response.status,'LOCAL_CHAT_UPSTREAM_REJECTED')
                            cove_receipt = (independent_cove_receipt(cove_state,decoded) if response.status == 200
                                and cove_state is not None else None)
                            audit_receipt = (inference_audit_receipt(obj,decoded) if response.status == 200
                                and support_receipt is not None and model == 'mimo9b' and cove_state is None and reflection_state is None and continuation_state is None else None)
                            reflection_report = (reflection_receipt(reflection_state,decoded) if response.status==200
                                and reflection_state is not None else None)
                            # Buffer the fully validated, bounded result while the
                            # inference lease still binds the backend identity.
                            # Publish the terminal response only after upstream
                            # closes and Coordinator releases the actual slot.
                            # Otherwise a zero-wait sequential client can observe
                            # success yet race the preceding request's lease.
                            provider_metrics.update(observed_provider_metrics(decoded))
                            if response.status==200 and guard_uncertain_generation:
                                cache_observation=native_cache_observation(obj.get('cache_prompt'),local_token_diagnostic.get('input_tokens'),provider_metrics)
                                if cache_observation['cache_intent_status']=='OFF_POSITIVE_REPORTED':
                                    # Dispatch still happened exactly once, but a contradictory
                                    # provider counter cannot support fresh-context qualification.
                                    # The continuation receipt is consumed as a bound
                                    # new visible output. An explicit contradictory cache
                                    # report must not qualify that output, even though the
                                    # HTTP body itself completed. Do not retry or infer
                                    # physical cache isolation from zero/missing counters.
                                    if continuation_state is not None:
                                        raise AdmissionError(502,'MODEL_LOCAL_CONTINUATION_CACHE_OFF_CONTRADICTION')
                                    for phase_receipt in (cove_receipt,reflection_report):
                                        if phase_receipt is not None:
                                            phase_receipt['physical_context_isolation_status']='PROVIDER_CACHE_OFF_CONTRADICTION'
                                # The continuation is later consumed as a new
                                # visible candidate. Explicit terminal native
                                # partition/decode disagreement cannot qualify
                                # it under the same measured budget/cache wire.
                                # Preserve missing counters as nonproof and the
                                # existing prompt alignment observation alone.
                                if (continuation_state is not None and
                                        'MISMATCH' in (cache_observation['prefill_partition_status'],
                                                       cache_observation['decode_counter_status'])):
                                    raise AdmissionError(502,'MODEL_LOCAL_CONTINUATION_NATIVE_ACCOUNTING_CONTRADICTION')
                            # This receipt binds a new visible continuation to its actual
                            # input accounting. An explicitly inconsistent total must not
                            # qualify raw prompt alignment as MATCH after metering rejected
                            # the same accounting. Absence of total remains nonproof.
                            if (response.status == 200 and continuation_state is not None
                                    and explicit_provider_total_tokens_conflict(decoded)):
                                raise AdmissionError(502,'MODEL_LOCAL_CONTINUATION_TOKEN_ACCOUNTING_CONTRADICTION')
                            continuation_report = (model_local_continuation_receipt(continuation_state,decoded) if response.status==200
                                and continuation_state is not None else None)
                            headers = [('Content-Type','application/json')]
                            if response.status==200 and resident_receipt is not None:
                                headers.append(('X-AI-Core-Resident-Only',json.dumps(resident_receipt,separators=(',',':'))))
                            if cache_observation is not None:
                                headers.append(('X-AI-Core-Native-Cache',json.dumps(cache_observation,separators=(',',':'))))
                            if response.status == 200 and inference_identity:
                                headers.append(('X-AI-Core-Weight-Identity',json.dumps(inference_identity,separators=(',',':'),ensure_ascii=True)))
                            if response.status == 200 and local_budget is not None:
                                headers.append(('X-AI-Core-Local-Token-Budget',json.dumps({'context_tokens':local_budget[0],'effective_max_tokens':local_budget[1]},separators=(',',':'))))
                                headers.extend(context_owner_capacity_headers(local_token_diagnostic))
                            if response.status == 200 and support_receipt is not None:
                                headers.append(('X-AI-Core-Inference-Support',json.dumps(support_receipt,separators=(',',':'),ensure_ascii=True)))
                            if audit_receipt is not None:
                                headers.append(('X-AI-Core-Inference-Audit',json.dumps(audit_receipt,separators=(',',':'),ensure_ascii=True)))
                            if cove_receipt is not None:
                                headers.append(('X-AI-Core-Inference-Cove',json.dumps(cove_receipt,separators=(',',':'),ensure_ascii=True)))
                            if reflection_report is not None:
                                headers.append(('X-AI-Core-Inference-Reflection',json.dumps(reflection_report,separators=(',',':'),ensure_ascii=True)))
                            if continuation_report is not None:
                                headers.append(('X-AI-Core-Inference-Continuation',json.dumps(continuation_report,separators=(',',':'),ensure_ascii=True)))
                            headers.append(('Content-Length',str(len(upstream))))
                            nonstream_response = (response.status, headers, upstream)
                    finally:
                        try:
                            conn.close()
                        finally:
                            if guard_uncertain_generation and generation_terminal_observed:
                                success = ((nonstream_response is not None and nonstream_response[0]==200)
                                           or (stream_terminal is not None and stream_terminal[1]))
                                if success:
                                    lane_after = lane_read(spec) if lane_before is not None else None
                                    lane_observation = lane_resource_interval(lane_before,lane_after)
                                    # Nonstream complete receipt is available
                                    # before response publication. Streaming
                                    # headers already sent; use existing
                                    # in-memory metrics only, no SSE mutation.
                                    if nonstream_response is not None:
                                        nonstream_response[1].append(('X-AI-Core-Lane-Resources',json.dumps(
                                            lane_observation,separators=(',',':'))))
                            if (guard_uncertain_generation and generation_transport_started
                                    and not generation_terminal_observed):
                                # A disconnected transport is not a verified
                                # backend cancel. Reuse existing durable recovery
                                # before this lease can advertise free capacity.
                                coordinator.reserve_uncertain_generation(model)
                                generation_outcome_unknown = True
                # The with block has closed the upstream and released the
                # existing lease. No second inference or automatic retry.
                # SSE chunks streamed while the lease was held, but terminal
                # success must not race release either. On release failure the
                # existing exception path closes the stream without [DONE].
                if terminal_native_failure_code is not None:
                    # A known failed stream accepted no final output; this
                    # receipt proves only Gate lease release, not physical
                    # backend idleness, cancellation or permission to retry.
                    scout_terminal_error = terminal_native_failure_code
                    error_payload = {'error': {'code': terminal_native_failure_code},
                                     'generation_outcome': 'FAILED',
                                     'gate_lease_status': 'RELEASED'}
                    stream_terminal = (('\n\nevent: error\ndata: ' +
                        json.dumps(error_payload) + '\n\n').encode('utf-8'), False)
                if stream_terminal is not None:
                    raw, success = stream_terminal
                    self.wfile.write(raw)
                    self.wfile.flush()
                    scout_response_write_completed = True
                    metric_success = success
                elif nonstream_response is not None:
                    status, headers, raw = nonstream_response
                    nonstream_headers_started = True
                    scout_http_status = status
                    self.send_response(status)
                    for key, value in headers:
                        self.send_header(key,value)
                    self.end_headers()
                    self.wfile.write(raw)
                    self.wfile.flush()
                    scout_response_write_completed = True
                    metric_success = status == 200
            except AdmissionError as error:
                scout_terminal_error = 'ADMISSION_ERROR'
                if not locals().get('stream_headers_sent', False) and not nonstream_headers_started:
                    payload = {'error': {'code': error.code}}
                    if error.code == 'ADMISSION_CANCELLED_BEFORE_DISPATCH' and not generation_transport_started:
                        payload['admission_cancel']={'schema': ADMISSION_CANCEL_SCHEMA,'dispatch_kind':'GENERATION_POST',
                                                     'dispatch_status':'NOT_STARTED'}
                        payload['generation_outcome']='NOT_EXECUTED'
                        payload['generation_outcome_scope']='GENERATION_POST_ONLY'
                    refusal_headers = ()
                    if generation_outcome_unknown:
                        payload.update(generation_outcome='UNKNOWN',backend_slot_status='RECOVERY_PENDING')
                    if local_token_diagnostic and error.code in ('LOCAL_CHAT_CONTEXT_INSUFFICIENT', 'LOCAL_CHAT_UPSTREAM_REJECTED'):
                        # Exact local counts only; never expose backend text or request content.
                        payload['token_budget'] = {key: value for key, value in local_token_diagnostic.items()
                                                  if key in ('context_tokens', 'input_tokens',
                                                             'requested_max_tokens', 'effective_max_tokens')}
                        if support_receipt is not None and error.code=='LOCAL_CHAT_CONTEXT_INSUFFICIENT':
                            capacity=exact_context_refusal_capacity(local_token_diagnostic)
                            if capacity is not None:
                                payload['context_capacity']=capacity
                                if not generation_transport_started and not generation_outcome_unknown:
                                    refusal_headers=exact_context_refusal_headers(support_receipt,local_token_diagnostic)
                    if not generation_transport_started and not generation_outcome_unknown:
                        refusal_headers += context_owner_capacity_headers(local_token_diagnostic)
                    if (local_token_diagnostic and error.code in ('LOCAL_CHAT_TOKEN_BUDGET_UNAVAILABLE',
                                                                   'LOCAL_CHAT_TOKEN_BUDGET_INVALID',
                                                                   'LOCAL_CHAT_TOKEN_COUNT_INVALID',
                                                                   'LOCAL_CHAT_TEMPLATE_INVALID',
                                                                   'LOCAL_CHAT_CONTEXT_UNVERIFIED',
                                                                   'LOCAL_CHAT_CONTEXT_OWNER_MISMATCH')):
                        payload['failure'] = {key: value for key, value in local_token_diagnostic.items()
                                              if key in ('stage', 'operation', 'upstream_status',
                                                         'failure_kind', 'exception_type', 'fallback') and value is not None}
                    scout_http_status = error.status
                    if error.code == 'ADMISSION_CANCELLED_BEFORE_DISPATCH':
                        if admission is not None and admission['cancel_reason'] == 'CONFIRMED_TRANSPORT_LOST':
                            self.close_connection = True
                        else:
                            try:
                                self._send(error.status,payload,headers=refusal_headers)
                                scout_response_write_completed = True
                            except OSError:
                                self.close_connection = True
                    else:
                        self._send(error.status,payload,headers=refusal_headers)
                        scout_response_write_completed = True
                else:
                    self.close_connection = True
            except (ValueError,UnicodeDecodeError):
                scout_terminal_error = 'VALUE_ERROR'
                if not locals().get('stream_headers_sent', False) and not nonstream_headers_started:
                    payload={'error':{'code':'BAD_REQUEST'}}
                    if generation_outcome_unknown:
                        payload={'error':{'code':'UPSTREAM_UNAVAILABLE'},'generation_outcome':'UNKNOWN','backend_slot_status':'RECOVERY_PENDING'}
                    scout_http_status = 503 if generation_outcome_unknown else 400
                    self._send(scout_http_status,payload)
                    scout_response_write_completed = True
                else:
                    self.close_connection = True
            except (OSError,TimeoutError,subprocess.TimeoutExpired,UpstreamHTTPException) as error:
                scout_terminal_error = 'TRANSPORT_ERROR'
                if error is generation_timeout_error:
                    scout_timeout_phase = generation_timeout_phase
                # The lease exits in finally; an ambiguous native write keeps
                # the existing orphan reservation until /slots verifies idle.
                # HTTP headers cannot be sent twice after SSE has started.
                if not locals().get('stream_headers_sent', False) and not nonstream_headers_started:
                    payload={'error':{'code':'UPSTREAM_UNAVAILABLE'}}
                    if generation_outcome_unknown:
                        payload.update(generation_outcome='UNKNOWN',backend_slot_status='RECOVERY_PENDING')
                        if isinstance(error,TimeoutError):
                            payload['transport_failure_kind']='UPSTREAM_TIMEOUT'
                            # Only the exact failed transport operation may
                            # name a phase. A later close/lease exception must
                            # not inherit that observation.
                            if error is generation_timeout_error:
                                payload['transport_failure_phase']=generation_timeout_phase
                    scout_http_status = 503
                    self._send(503,payload)
                    scout_response_write_completed = True
                else:
                    self.close_connection = True
            finally:
                coordinator.finish_admission(admission)
                log_scout_correlation(scout_correlation,scout_attempt,'FINAL',metric_started,
                    backend_transport=('TERMINAL_OBSERVED' if generation_terminal_observed else
                        'OUTCOME_UNKNOWN' if generation_transport_started else 'NOT_ATTEMPTED'),
                    recovery_reserved=generation_outcome_unknown,
                    response_status_attempted=scout_http_status,
                    response_write_completed=scout_response_write_completed,
                    metric_success=metric_success,
                    terminal_error=scout_terminal_error,
                    timeout_phase=scout_timeout_phase)
                coordinator.record_inference(
                    metric_model, int((time.monotonic()-metric_started)*1000),
                    metric_success, first_token_ms=metric_first_token_ms,
                    output_tokens=provider_metrics.get('output_tokens',metric_output_tokens),
                    provider_metrics=provider_metrics,lane_observation=lane_observation,cache_observation=cache_observation)
    return Handler


def run_servers(coordinator, token, state_dir, *, training_owner=None, teacher_paid_owner=None):
    if not token:
        raise ValueError('EXISTING_API_KEY_REQUIRED')
    if any(spec.get('backend_socket') for spec in coordinator.specs.values()):
        if not os.path.ismount(BACKEND_UNIX_DIRECTORY):
            raise AdmissionError(503, 'BACKEND_UNIX_GATE_VOLUME_NOT_MOUNTED')
    folder = Path(state_dir)
    folder.mkdir(mode=0o700,parents=True,exist_ok=True)
    lockfile = folder/'per-model-gate.lock'
    with lockfile.open('a+') as lock:
        try:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise AdmissionError(409,'GATE_ALREADY_RUNNING') from error
        coordinator.configure_recovery(folder)
        coordinator.configure_metrics(folder)
        coordinator.preflight()
        servers = []
        started_servers = []
        teacher_reconciler=None
        try:
            for model,spec in coordinator.specs.items():
                server = ThreadingHTTPServer(('127.0.0.1',spec['gate_port']),
                                             make_handler(coordinator,model,token,training_owner=training_owner))
                server.daemon_threads = True
                servers.append(server)
            # External inference does not own a Docker lease or resident slot.
            # It shares this same Gate process and existing API credential.
            token_file = os.environ.get('AI_CORE_OPENROUTER_TOKEN_FILE')
            if token_file:
                if __package__:
                    from .remote_model_gate import make_remote_handler, read_caller_token, REMOTE_PORT, TeacherReconciliation
                else:
                    from remote_model_gate import make_remote_handler, read_caller_token, REMOTE_PORT, TeacherReconciliation
                if REMOTE_PORT in {s['gate_port'] for s in coordinator.specs.values()}:
                    raise AdmissionError(503, 'REMOTE_GATE_PORT_COLLISION')
                try:
                    remote_caller = read_caller_token(token_file)
                except (OSError, ValueError) as error:
                    raise AdmissionError(503, 'REMOTE_GATE_CALLER_NOT_READY') from error
                if teacher_paid_owner is None:
                    if __package__:
                        from .teacher_accounting import connect_teacher_paid_owner,AccountingError
                    else:
                        from teacher_accounting import connect_teacher_paid_owner,AccountingError
                    try:
                        teacher_paid_owner=connect_teacher_paid_owner(
                            folder,os.environ.get("AI_CORE_TEACHER_AUTHORITY_SHA256"),
                            training_authority_sha256=os.environ.get("AI_CORE_TRAINING_AUTHORITY_SHA256"))
                    except (AccountingError,AdmissionError,OSError,ValueError):
                        # Missing/corrupt owner or migration blocks paid calls,
                        # not unrelated local inference or health endpoints.
                        print("AI_CORE_PAID_OWNER=UNAVAILABLE",file=sys.stderr)
                if teacher_paid_owner is not None:
                    teacher_reconciler=TeacherReconciliation(teacher_paid_owner,remote_caller)
                kb_coverage_reader=None
                if training_owner is not None:
                    if __package__:
                        from .training_kb_transport import call as read_kb_owner
                    else:
                        from training_kb_transport import call as read_kb_owner
                    def kb_coverage_reader(need):
                        try:
                            return read_kb_owner(folder,os.geteuid(),"read_auto_coverage",need)
                        except (AdmissionError,OSError,ValueError,TypeError) as error:
                            # No fallback to search rank, caller-provided data,
                            # external inference, or a newly issued decision.
                            raise ValueError("TEACHER_COVERAGE_OWNER_UNAVAILABLE") from error
                remote = ThreadingHTTPServer(('127.0.0.1', REMOTE_PORT),
                                             make_remote_handler(token, remote_caller,paid_owner=teacher_paid_owner,
                                                                 kb_coverage_reader=kb_coverage_reader))
                remote.daemon_threads = True
                servers.append(remote)
            for server in servers:
                threading.Thread(target=server.serve_forever,daemon=True).start()
                started_servers.append(server)
            stop = threading.Event()
            def on_signal(*_):
                stop.set()
            signal.signal(signal.SIGINT,on_signal)
            signal.signal(signal.SIGTERM,on_signal)
            while not stop.wait(2):
                if teacher_reconciler is not None:
                    teacher_reconciler.poll()
                if training_owner is not None and callable(getattr(training_owner,"poll_next_replay",None)):
                    training_owner.poll_next_replay()
                try:
                    coordinator.handoff_expire()
                except AdmissionError:
                    # A Docker stop failure or leased model must not terminate
                    # the sole gate process and strand a third resident.
                    # The reservation stays set, and next tick retries.
                    pass
                try:
                    coordinator.reap()
                except (AdmissionError, OSError, subprocess.TimeoutExpired):
                    # A transient Docker failure must not kill the only
                    # shared gate. Transition markers are cleared by reap().
                    # The next maintenance cycle retries eligible models.
                    pass
        finally:
            for server in started_servers:
                server.shutdown()
            for server in servers:
                server.server_close()


def main(argv=None, *, training_owner=None, teacher_paid_owner=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--compose',default=str(Path(__file__).resolve().parents[1]/'compose.runtime.yml'))
    parser.add_argument('--policy',default=str(DEFAULT_POLICY))
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--serve',action='store_true')
    parser.add_argument('--exclusive-traffic',action='store_true')
    parser.add_argument('--isolated-small-model-benchmark',action='store_true')
    parser.add_argument('--isolated-full-cpu-qualification',action='store_true')
    parser.add_argument('--state-dir',default='/home/admin1/projects/ai-core/.ai-core')
    args = parser.parse_args(argv)
    if args.preflight == args.serve:
        parser.error('choose exactly one of --preflight or --serve')
    policy = load_policy(args.policy)
    specs = model_specs_from_compose(args.compose,policy)
    if args.preflight:
        print('MODEL_GATE_PREFLIGHT=PASS MODEL_COUNT='+str(len(specs))+
              ' PORTS='+','.join(str(x['gate_port']) for x in specs.values()))
        return 0
    if not args.exclusive_traffic:
        parser.error('--serve requires --exclusive-traffic')
    profile, benchmark = shared_resource_policy(policy)
    if profile == HISTORICAL_SHARED_PARENT_PROFILE:
        parser.error('historical PR12 profile is preflight-only')
    cpu_qualification = profile in CONTABO_CPU_QUALIFICATIONS
    if args.isolated_full_cpu_qualification != cpu_qualification:
        parser.error('isolated CPU qualification requires matching explicit policy and serve flag')
    if args.isolated_small_model_benchmark != (benchmark is not None):
        parser.error('isolated small-model benchmark requires matching explicit policy and serve flag')
    if benchmark is not None or cpu_qualification:
        # Use the existing canonical Gate volume/lock and lease journal, never
        # a substitute state directory that could create a second owner.
        if (Path(args.state_dir) != Path('/run/ai-core') or not os.path.ismount(args.state_dir)
                or os.environ.get('AI_CORE_OPENROUTER_TOKEN_FILE')
                or os.environ.get('AI_CORE_TRAINING_OWNER_UID')
                or (cpu_qualification and (training_owner is not None or teacher_paid_owner is not None))):
            parser.error(('isolated CPU qualification' if cpu_qualification else 'isolated benchmark') + ' requires existing Gate owner volume and no remote/training owner')
    key = os.environ.get('AI_CORE_API_KEY','')
    if len(key) < 16:
        parser.error('AI_CORE_API_KEY environment must be configured')
    budget = verify_parent_budget(specs,policy)
    print('MODEL_GATE_PARENT_BUDGET=PASS CPU_CORES='+str(budget['parent_cpu_cores'])+
          ' MAX_BYTES='+str(budget['parent_memory_max']))
    driver = ExistingContainerDriver(args.compose)
    driver.assert_retired_backends_stopped(specs)
    coordinator = Coordinator(specs,driver,max_loaded=policy['max_resident'],
                              max_active=policy['max_active'],
                              idle_seconds=policy['idle_seconds'],
                              restore_warm=policy.get('restore_warm',False),
                              personal_model_resource_profile=policy.get('personal_model_resource_profile', False),
                              small_model_benchmark_max_requests=benchmark)
    print('MODEL_GATE_MODE=EXCLUSIVE_RESIDENCY')
    if training_owner is None:
        if __package__:
            from .training_owner import connect_training_owner
        else:
            from training_owner import connect_training_owner
        training_owner=connect_training_owner(args.state_dir,os.environ.get("AI_CORE_TRAINING_OWNER_UID"),
                                              prepare_training=coordinator.prepare_training)
    run_servers(coordinator,key,args.state_dir,training_owner=training_owner,
                teacher_paid_owner=teacher_paid_owner)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (AdmissionError,ValueError) as error:
        code = error.code if isinstance(error,AdmissionError) else str(error)
        print('MODEL_GATE=FAIL|'+code,file=sys.stderr)
        sys.exit(1)
