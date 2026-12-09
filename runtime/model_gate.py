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

DEFAULT_POLICY = Path(__file__).with_name('model-policy.yaml')
MAX_REQUEST_BYTES = 1024 * 1024
MAX_RESPONSE_BYTES = 16 * 1024 * 1024
# Serving-only models use the same inference identity and exact local token
# budget as the existing pair, but cannot inherit their trained adapters.
PUBLIC_DISTILLED_MODELS = frozenset(('deepseek4b','qwen38','mimo9b','dasd4b'))
LOCAL_CHAT_MODELS = PUBLIC_DISTILLED_MODELS | {'qwen35','coder'}
PUBLIC_DISTILLED_WARM_MODELS = PUBLIC_DISTILLED_MODELS - {'dasd4b'}


def valid_shared_parent_models(models):
    """Accept the exact four-model profile or its existing cold legacy bridge."""
    return (set(models) in (PUBLIC_DISTILLED_MODELS, LOCAL_CHAT_MODELS)
            and {m for m, item in models.items() if item.get('warm')} == PUBLIC_DISTILLED_WARM_MODELS
            and not any(item.get('exclusive_inference', False) for item in models.values()))


BACKEND_UNIX_DIRECTORY = '/run/ai-core-backend'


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
    def read(method, path, body=None, *, optional=False):
        conn = backend_http_connection(spec, timeout=15)
        try:
            conn.request(method, path, body=None if body is None else
                         json.dumps(body, ensure_ascii=False).encode("utf-8"),
                         headers={"Content-Type": "application/json"})
            response = conn.getresponse()
            raw = response.read(MAX_RESPONSE_BYTES + 1)
            if optional and response.status in (404, 405):
                return None
            if response.status != 200 or len(raw) > MAX_RESPONSE_BYTES:
                raise AdmissionError(503, scope + "_TOKEN_BUDGET_UNAVAILABLE")
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise AdmissionError(503, scope + "_TOKEN_BUDGET_INVALID")
            return value
        except (OSError, ValueError, TypeError, UpstreamHTTPException) as exc:
            raise AdmissionError(503, scope + "_TOKEN_BUDGET_UNAVAILABLE") from exc
        finally:
            conn.close()

    props = read("GET", "/props")
    settings = props.get("default_generation_settings")
    context = settings.get("n_ctx") if isinstance(settings, dict) else None
    if type(context) is not int or context < 1 or props.get("total_slots") != 1:
        raise AdmissionError(503, scope + "_CONTEXT_UNVERIFIED")
    # Preserve the adopted 8192-token context limit even if the live backend
    # reports a larger context. Allow a small margin for BOS/template variation.
    if practice:
        context = min(context, 8192)
    # Native llama.cpp counts the same chat-completion request, including its
    # template/tool/schema options. Only older builds lacking this endpoint
    # use the previously qualified apply-template + tokenize fallback.
    # https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
    native = read("POST", "/v1/chat/completions/input_tokens", payload, optional=True)
    if native is not None:
        input_tokens = native.get("input_tokens")
        if type(input_tokens) is not int or input_tokens < 1:
            raise AdmissionError(503, scope + "_TOKEN_COUNT_INVALID")
    else:
        rendered = read("POST", "/apply-template", payload).get("prompt")
        if not isinstance(rendered, str) or not rendered.strip():
            raise AdmissionError(503, scope + "_TEMPLATE_INVALID")
        tokens = read("POST", "/tokenize", {"content": rendered, "add_special": True,
                                           "parse_special": True}).get("tokens")
        if not isinstance(tokens, list) or not tokens or any(type(t) is not int or t < 0 for t in tokens):
            raise AdmissionError(503, scope + "_TOKEN_COUNT_INVALID")
        input_tokens = len(tokens)
    budget = context - input_tokens - 32
    enough = budget >= min(256, requested)
    if diagnostic is not None:
        diagnostic.update(context_tokens=context, input_tokens=input_tokens,
                          requested_max_tokens=requested,
                          effective_max_tokens=min(requested, budget) if enough else 0)
    if not enough:
        raise AdmissionError(422, scope + "_CONTEXT_INSUFFICIENT")
    return context, min(requested, budget)



def student_practice_token_budget(spec, payload):
    return local_chat_token_budget(spec, payload, practice=True)

class AdmissionError(Exception):
    def __init__(self, status, code):
        self.status, self.code = status, code
        super().__init__(code)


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
        if type(item.get('exclusive_inference', False)) is not bool:
            raise ValueError('INVALID_EXCLUSIVE_INFERENCE_POLICY:' + model)
        port = item.get('gate_port')
        if type(port) is not int or not (1024 <= port <= 65535):
            raise ValueError('INVALID_GATE_PORT:' + model)
    shared = policy.get('parent_cpu_shared', False)
    if type(shared) is not bool or (shared and not valid_shared_parent_models(models)):
        raise ValueError('INVALID_SHARED_PARENT_CPU_POLICY')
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
    if shared and (max_loaded != 4 or max_active != 4 or not policy.get("restore_warm")):
        raise ValueError("INVALID_SHARED_PARENT_CPU_POLICY")
    return policy


def parse_bytes(value):
    match = re.fullmatch(r'([1-9][0-9]*)([kmg])', str(value).lower())
    if not match:
        raise ValueError('INVALID_MEMORY_LIMIT')
    return int(match.group(1)) * {'k':1024, 'm':1024**2, 'g':1024**3}[match.group(2)]


def model_specs_from_compose(path, policy):
    """Derive model IDs, limits and backend ports from existing Compose source."""
    cfg = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    services = cfg.get('services') or {}
    specs = {}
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
        if policy.get('parent_cpu_shared', False):
            if svc.get('cgroup_parent') != 'ai-core.slice' or svc.get('cpuset') != '0-5':
                raise ValueError('SHARED_CPU_BACKEND_NOT_PARENT_BOUND:' + model)
            specs[model]['parent_cpu_shared'] = True
        if item.get('exclusive_inference', False):
            specs[model]['exclusive_inference'] = True
        if unix:
            specs[model]['backend_socket'] = expected_socket
        else:
            specs[model]['backend_port'] = int(parts[1])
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
                             reverse=True)[:policy.get('max_active',count)])
    if policy.get('parent_cpu_shared', False):
        # Only this serving profile may share child CPU ceilings. The kernel
        # parent quota is authoritative, and each child is checked at inspect.
        if (not valid_shared_parent_models(specs)
                or policy.get('max_resident') != 4 or policy.get('max_active') != 4
                or not all(s.get('parent_cpu_shared') for s in specs.values())
                or int(period) <= 0 or int(quota) != 6 * int(period)
                or mem_high > 34 * 1024**3 or mem_max > 36 * 1024**3
                or maximum_memory > mem_high
                or any(s['cpu_limit'] > cpu_cores for s in specs.values())):
            raise AdmissionError(409, 'SHARED_PARENT_BUDGET_INVALID')
        maximum_cpu = min(maximum_cpu, cpu_cores)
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

    def _run(self, *args):
        result = subprocess.run(['docker', *args], capture_output=True, text=True,
                                timeout=self.timeout, check=False)
        if result.returncode:
            raise AdmissionError(503, 'EXISTING_CONTAINER_COMMAND_FAILED')
        return result.stdout.strip()

    def assert_retired_backends_stopped(self, specs):
        """The two-model production policy must not hide legacy residents."""
        if PUBLIC_DISTILLED_MODELS <= set(specs):
            # The existing transition may keep both legacy listeners cold.
            # No unaccounted legacy backend or training owner may run beside it.
            running=set(self._run("ps","--format","{{.Names}}").splitlines())
            if "ai-core-training-owner" in running:
                raise AdmissionError(409,"TRAINING_OWNER_STILL_RUNNING")
            retired={"ai-granite","ai-qwen3","ai-ministral","ai-coder","ai-qwen35"}
            retired -= {"ai-"+m for m in specs}
            if running & retired:
                raise AdmissionError(409,"RETIRED_BACKEND_STILL_RUNNING")
            return
        if set(specs) != {"coder","qwen35"}:
            return
        running=set(self._run("ps","--filter","label=com.docker.compose.project=ai-core",
                              "--format","{{.Names}}").splitlines())
        if running & {"ai-granite","ai-qwen3","ai-ministral"}:
            raise AdmissionError(409,"RETIRED_BACKEND_STILL_RUNNING")

    def _inspect(self, spec):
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
        if spec.get('parent_cpu_shared') and hc.get('CpusetCpus') != '0-5':
            raise AdmissionError(409, 'BACKEND_CPUSET_MISMATCH')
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
        if '-m' not in cmd or cmd.index('-m')+1 >= len(cmd) or cmd[cmd.index('-m')+1] != spec['model_id']:
            raise AdmissionError(409, 'BACKEND_MODEL_ID_MISMATCH')
        if spec.get('backend_socket'):
            if ('--host' not in cmd or cmd.index('--host')+1 >= len(cmd) or
                    cmd[cmd.index('--host')+1] != spec['backend_socket']):
                raise AdmissionError(409, 'BACKEND_UNIX_LISTENER_MISMATCH')
        return container

    def running(self, spec):
        try:
            return self._inspect(spec).get('State',{}).get('Running') is True
        except AdmissionError:
            # A crash between Compose stop/create can leave just the target
            # absent. Only a real SWITCHING marker and a positive Docker
            # absence observation allow the other models/Gate to recover.
            if self.adapter_folder is not None and spec["service"] in ("qwen35","coder"):
                try:read_adapter_route(self.adapter_folder,spec["service"])
                except AdmissionError as route_error:
                    if route_error.code=="ADAPTER_SWITCH_RECOVERY_REQUIRED":
                        existing=self._run("ps","-a","--filter","name=^/ai-"+spec["service"]+"$","--format","{{.ID}}")
                        if existing=="":return False
            raise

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
            slots = json.loads(response.read(65536).decode('utf-8'))
            return (isinstance(slots, list) and bool(slots)
                    and all(isinstance(slot, dict)
                            and type(slot.get('is_processing')) is bool
                            and not slot['is_processing']
                            for slot in slots))
        except (OSError, ValueError, TypeError, TimeoutError,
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


class Coordinator:
    """All model-specific API listeners share one lease/capacity owner."""
    def __init__(self, specs, driver, max_loaded=2, max_active=2, idle_seconds=120,
                 start_timeout=180, clock=time.monotonic,
                 handoff_budget_check=None, restore_warm=False):
        if not (1 <= max_loaded <= len(specs) and 1 <= max_active <= max_loaded):
            raise ValueError('INVALID_ADMISSION_LIMITS')
        self.specs, self.driver = specs, driver
        self.parent_cpu_shared = bool(specs) and all(s.get('parent_cpu_shared') for s in specs.values())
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
                         first_token_ms=None, output_tokens=None):
        """Store numbers only, never client, prompt, answer, or headers."""
        if model not in self.specs:
            return
        sample = {'model': model, 'elapsed_ms': max(0, int(elapsed_ms)),
                  'success': bool(success), 'first_token_ms': first_token_ms,
                  'output_tokens': output_tokens}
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
                    raw = stream.read(65537)
                if len(raw) > 65536:
                    raise ValueError('METRIC_FILE_TOO_LARGE')
                payload = json.loads(raw.decode('utf-8'))
                samples = payload['samples']
                if (type(payload.get('schema')) is not int or
                        payload['schema'] != 1 or
                        not isinstance(samples, list) or len(samples) > 256):
                    raise ValueError('METRIC_SCHEMA_INVALID')
                for sample in samples:
                    if not isinstance(sample, dict) or set(sample) != {
                            'model', 'elapsed_ms', 'success',
                            'first_token_ms', 'output_tokens'}:
                        raise ValueError('METRIC_FIELDS_INVALID')
                    if (sample['model'] not in self.specs or
                            type(sample['elapsed_ms']) is not int or
                            not 0 <= sample['elapsed_ms'] <= 86_400_000 or
                            type(sample['success']) is not bool):
                        raise ValueError('METRIC_VALUES_INVALID')
                    for field in ('first_token_ms', 'output_tokens'):
                        v = sample[field]
                        if v is not None and (type(v) is not int or
                                              not 0 <= v <= 86_400_000):
                            raise ValueError('METRIC_VALUES_INVALID')
                self.metric_samples.extend(samples)
            except (OSError, UnicodeError, ValueError, TypeError, KeyError):
                self.metric_journal_state = 'CORRUPT'
                self.metric_samples.clear()

    def _persist_metric_samples(self):
        if self.metric_journal is None:
            return
        # Called only under metric_lock. Atomic replace prevents partial
        # JSON when Gate is terminated, and samples never contain text.
        temp = self.metric_journal.with_suffix('.tmp')
        payload = json.dumps({'schema': 1, 'samples': list(self.metric_samples)},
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
        return {'window_capacity': 256, 'window_completed': len(samples),
                'persistence': self.metric_journal_state,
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
            # Distilled serving-only models cannot share the training owner.
            # Reuse its writer scope as a shared exclusion lease instead of
            # requesting a nonexistent model-specific training lock.
            if model in PUBLIC_DISTILLED_MODELS:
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
                records = json.loads(response.read(65536).decode('utf-8'))
                return (isinstance(records, list) and len(records) > 0 and
                        all(isinstance(slot, dict) and
                            type(slot.get('is_processing')) is bool and
                            not slot['is_processing'] for slot in records))
            finally:
                connection.close()
        except (OSError, ValueError, TypeError, TimeoutError):
            return False

    def recover_orphans(self):
        with self._resource_guard():
            return self._recover_orphans()

    def _recover_orphans(self):
        # Do not infer idle status from /health. Require two independent
        # /slots observations; lack of a supported slots API fails closed.
        with self.lock:
            candidates = list(self.orphaned)
        for model in candidates:
            running = self.driver.running(self.specs[model])
            idle = not running or self._backend_slots_idle(model)
            with self.lock:
                if model not in self.orphaned:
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

    def acquire(self, model):
        guard = self._resource_guard(model)
        guard.__enter__()
        try:
            acquired = self._acquire(model)
            with self.lock:
                self.resource_leases[acquired] = guard
            return acquired
        except BaseException:
            guard.__exit__(None, None, None)
            raise

    def _assert_inference_compatibility(self, model):
        # Under self.lock. Active, orphaned and cold-loading backends all
        # occupy the exclusion boundary; idle resident weights do not.
        occupied = ({m for m, n in self.active.items() if n}
                    | self.orphaned | self.transitioning) - {model}
        if occupied and (self.specs[model].get('exclusive_inference', False)
                         or any(self.specs[m].get('exclusive_inference', False)
                                for m in occupied)):
            raise AdmissionError(429, 'MODEL_EXCLUSIVE_INFERENCE_BUSY')

    def _acquire(self, model, *, warm_only=False):
        if model not in self.specs:
            raise AdmissionError(404, 'UNKNOWN_MODEL')
        if self.resource_folder is not None:
            read_adapter_route(self.resource_folder,model)
        spec = self.specs[model]
        previous = None
        semaphore_acquired = False
        with self.lock:
            if warm_only and (self.waiters or self.transitioning or self.handoff
                    or model in self.running() or len(self.running())>=self.max_loaded):
                raise AdmissionError(429,"WARM_RESTORE_DEFERRED")
            if model in self.orphaned:
                raise AdmissionError(503, 'ORPHANED_LEASE_RECOVERY_PENDING')
            if self.active[model]:
                raise AdmissionError(429, 'MODEL_CONCURRENCY_LIMIT')
            self._assert_inference_compatibility(model)
            # After Gate restart, an orphaned backend may still be executing
            # a detached inference. Its unknown lease reserves one GLOBAL
            # inference slot until /slots proves that model idle. The local
            # semaphore alone only knows leases acquired by this process.
            if sum(self.active.values()) + len(self.orphaned) >= self.max_active:
                raise AdmissionError(429, 'GLOBAL_CONCURRENCY_LIMIT')
            if model in self.transitioning:
                raise AdmissionError(429, 'MODEL_TRANSITION_BUSY')
            if self.driver.running(spec):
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
        try:
            with self.lock:
                self._make_room(model)
            self.driver.start(spec)
            deadline = self.clock() + self.start_timeout
            while self.clock() < deadline:
                if self.driver.healthy(spec):
                    break
                time.sleep(0.4)
            else:
                raise AdmissionError(503, 'MODEL_START_TIMEOUT')
            with self.lock:
                self._assert_inference_compatibility(model)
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
            with self.lock:
                try:
                    self._restore_previous(model, previous)
                except Exception as error:
                    raise AdmissionError(503, 'MODEL_START_ROLLBACK_FAILED') from error
            raise
        finally:
            with self.lock:
                self.transitioning.discard(model)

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

    def _next_waiter(self, model=None):
        # Preserve arrival order within a client while preventing a single
        # busy client from always winning the next shared inference slot.
        # Client labels are advisory; authentication remains the API key.
        if not self.waiters:
            return None
        scoped = (self.scoped_training or self.parent_cpu_shared) and model in self.specs
        available = [ticket for ticket in self.waiters
                     if ticket not in self.waiter_inflight and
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

    def acquire_wait(self, model, wait_seconds=0, client='default'):
        # Explicit opt-in, bounded FIFO within each client; no active slot is reserved while
        # requests wait, and slow Docker transitions run outside the queue lock.
        if type(wait_seconds) not in (int, float) or not 0 <= wait_seconds <= 30:
            raise AdmissionError(422, 'INVALID_WAIT_DEADLINE')
        if not isinstance(client, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._:-]{0,63}', client):
            raise AdmissionError(422, 'INVALID_CLIENT_LABEL')
        if not wait_seconds:
            # Fail-fast traffic cannot jump ahead of clients that elected to
            # wait. Keep admission FIFO across both request classes.
            with self.wait_condition:
                # A dispatched cold loader is no longer queued for an
                # inference slot. READY fail-fast calls must not be blocked
                # by it, while undispatched waiting callers retain priority.
                if self._next_waiter(model) is not None:
                    raise AdmissionError(429, 'ADMISSION_QUEUE_BUSY')
            return self.acquire(model)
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
                self.waiters.append(ticket)
                self.waiter_clients[ticket] = client
                self.waiter_models[ticket] = model
        try:
            while True:
                with self.wait_condition:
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
                self.wait_condition.notify_all()

    @contextlib.contextmanager
    def lease(self, model, wait_seconds=0, client='default', inference_identity=None):
        self.acquire_wait(model, wait_seconds, client=client)
        try:
            route = None
            if self.resource_folder is not None and isinstance(self.driver,ExistingContainerDriver):
                route = self.driver.verify_adapter_route(self.specs[model],self.resource_folder)
            if inference_identity is not None and model in LOCAL_CHAT_MODELS:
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
            yield self.specs[model]
        finally:
            self.release(model)

    def _verify_handoff_budget(self):
        # Parent CPU quota governs active inference, not the number of
        # idle-but-resident models during a short handoff.
        budget = verify_parent_budget(
            self.specs, {'max_resident': self.max_loaded if self.parent_cpu_shared else self.max_active,
                         'max_active': self.max_active,
                         'parent_cpu_shared': self.parent_cpu_shared})
        projected = sum(sorted(
            (item['memory_limit_bytes'] for item in self.specs.values()),
            reverse=True)[:max(3,self.max_loaded)])
        if projected > budget['parent_memory_max']:
            raise AdmissionError(409, 'HANDOFF_MEMORY_CEILING_EXCEEDED')
        # A theoretical 3-container ceiling is insufficient when other
        # work/cache already occupies the parent. Read live usage before
        # starting the third backend; keep 1 GiB below the established High.
        try:
            current = int((parent_cgroup_folder() / 'memory.current')
                          .read_text().strip())
        except (OSError, ValueError) as error:
            raise AdmissionError(503, 'HANDOFF_MEMORY_CURRENT_UNAVAILABLE') from error
        # A newly started backend can use its entire container ceiling
        # while loading. Keep 1 GiB below High, without treating clean,
        # *unmapped* cache left by stopped models as pinned RAM.
        largest = max(item['memory_limit_bytes'] for item in self.specs.values())
        projected_live = current + largest + 1024**3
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
                raise AdmissionError(503, 'HANDOFF_MEMORY_STAT_UNAVAILABLE') from error
            # Subtract mapped pages, dirty/writeback pages and tmpfs before
            # discounting even clean page cache. Admit only half the remaining
            # *unmapped clean file* estimate; Linux memory.high must still
            # reclaim it. Never lower the actual cgroup limits.
            clean_unmapped = max(
                0, stats['file'] - stats['file_mapped']
                   - stats['file_dirty'] - stats['file_writeback']
                   - stats['shmem'])
            cache_allowance = clean_unmapped // 2
            if projected_live - cache_allowance > budget['parent_memory_high']:
                raise AdmissionError(429, 'HANDOFF_INSUFFICIENT_LIVE_HEADROOM')
        return {**budget, 'selected_memory_ceiling': projected,
                'parent_memory_current': current,
                'estimated_clean_cache_allowance': cache_allowance}

    def handoff_begin(self, previous, target, owner, ttl=120):
        with self._resource_guard():
            return self._handoff_begin(previous, target, owner, ttl)

    def _handoff_begin(self, previous, target, owner, ttl=120):
        """Reserve one temporary third resident; no HTTP/public API implied.

        The existing ready model remains usable. A handoff reservation is
        explicitly owner-bound and short-lived; a second transition is denied.
        """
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
            if len(loaded) + int(needs_start) > max(3,self.max_loaded):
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
                if len(self.running()) > max(3,self.max_loaded):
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
            if (completed and self.max_loaded >= 3 and self.restore_warm
                    and self.specs[victim]['warm'] and len(self.running()) <= self.max_loaded):
                # Handoff changes the caller's model, not the configured
                # permanent warm set when both fit in the normal budget.
                victim = None
            if completed and victim is not None and victim not in self.running():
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
            finally:
                with self.lock:
                    self.transitioning.discard(model)
        raise AdmissionError(503, 'REAPER_TRANSITION_LIMIT')


def make_handler(coordinator, model, api_key, *, training_owner=None):
    class Handler(BaseHTTPRequestHandler):
        server_version = 'AICoreModelGate/1'
        def log_message(self, fmt, *args):
            return
        def _auth(self):
            return hmac.compare_digest(self.headers.get('Authorization',''),'Bearer '+api_key)
        def _send(self, status, payload):
            raw = json.dumps(payload,ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(raw)))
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
                self._send(200, {'source_sha256': digest,
                                 'gate_model': model})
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
                            'cpu_stat': cpu_stat, 'memory_events': memory_events,
                            'pressure': pressure,
                            'active': active, 'queued': queued,
                            'exclusive_inference_models': sorted(m for m, s in coordinator.specs.items() if s.get('exclusive_inference', False)),
                            'parent_cpu_shared': coordinator.parent_cpu_shared,
                            'max_active': coordinator.max_active,
                            'admission_inflight': inflight,
                            'transitioning': transitioning,
                            'recovery_pending': recovery_pending}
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
            local_token_diagnostic = {}
            response_started = False

            def send_inference_error(status, payload):
                # A disconnected downstream client cannot receive a second
                # response. Preserve failure accounting and lease release.
                if response_started:
                    self.close_connection = True
                    return
                try:
                    self._send(status, payload)
                except OSError:
                    self.close_connection = True

            try:
                length = int(self.headers.get('Content-Length','-1'))
                if length < 1 or length > MAX_REQUEST_BYTES:
                    raise AdmissionError(413,'INVALID_REQUEST_SIZE')
                obj = json.loads(self.rfile.read(length).decode('utf-8'))
                if not isinstance(obj,dict) or not isinstance(obj.get('stream',False),bool):
                    raise AdmissionError(422,'INVALID_STREAM_FLAG')
                target_id = coordinator.specs[model]['model_id']
                if obj.get('model') not in (target_id,model+'/'+target_id):
                    raise AdmissionError(422,'WRONG_MODEL_FOR_ENDPOINT')
                if model in LOCAL_CHAT_MODELS and 'lora' in obj:
                    raise AdmissionError(422,'ADAPTER_OVERRIDE_NOT_AUTHORIZED')
                obj['model'] = target_id
                metric_model = model
                body = json.dumps(obj,ensure_ascii=False).encode('utf-8')
                wait_raw = self.headers.get('X-AI-Core-Wait-Ms', '0')
                if not re.fullmatch(r'[0-9]{1,5}', wait_raw):
                    raise AdmissionError(422, 'INVALID_WAIT_DEADLINE')
                wait_ms = int(wait_raw)
                if wait_ms > 30000:
                    raise AdmissionError(422, 'INVALID_WAIT_DEADLINE')
                client = self.headers.get('X-AI-Core-Client', 'default')
                inference_identity = {}
                expected_binding = self.headers.get('X-AI-Core-Expected-Weight-Binding')
                if expected_binding is not None and (model not in ('qwen35','coder') or not re.fullmatch(r'[a-f0-9]{64}',expected_binding)):
                    raise AdmissionError(422,'INVALID_EXPECTED_WEIGHT_BINDING')
                with coordinator.lease(model, wait_seconds=wait_ms / 1000, client=client, inference_identity=inference_identity) as spec:
                    if expected_binding is not None and inference_identity.get('binding_digest') != expected_binding:
                        raise AdmissionError(409,'INFERENCE_WEIGHT_BINDING_MISMATCH')
                    practice_budget = None
                    local_budget = None
                    if client == 'student-practice' and model in ('qwen35','coder') and obj.get('max_tokens') == 8192:
                        if obj.get('stream',False):
                            raise AdmissionError(422,'STUDENT_PRACTICE_STREAM_NOT_SUPPORTED')
                        practice_budget = student_practice_token_budget(spec, obj)
                        obj['max_tokens'] = practice_budget[1]
                        body = json.dumps(obj,ensure_ascii=False).encode('utf-8')
                    elif (client == 'debug-ai' and model in LOCAL_CHAT_MODELS
                          and type(obj.get('max_tokens')) is int and obj['max_tokens'] > 0):
                        local_budget = local_chat_token_budget(spec, obj, diagnostic=local_token_diagnostic)
                        obj['max_tokens'] = local_budget[1]
                        body = json.dumps(obj,ensure_ascii=False).encode('utf-8')
                    conn = backend_http_connection(spec, timeout=600, upstream=True)
                    try:
                        conn.request('POST','/v1/chat/completions',body=body,
                                     headers={'Content-Type':'application/json'})
                        try:
                            response = conn.getresponse()
                        except TimeoutError as error:
                            # The request was sent; only the response-header wait expired.
                            # This is not proof of model execution or permission to replay.
                            raise AdmissionError(503,'UPSTREAM_RESPONSE_HEADER_TIMEOUT') from error
                        if obj.get('stream',False):
                            if response.status != 200 or not response.getheader('Content-Type','').lower().startswith('text/event-stream'):
                                raise AdmissionError(502,'UPSTREAM_STREAM_CONTRACT_INVALID')
                            # Keep the shared model lease until the upstream SSE
                            # stream terminates (including client disconnect).
                            response_started = True
                            self.send_response(200)
                            self.send_header('Content-Type','text/event-stream')
                            if inference_identity:
                                self.send_header('X-AI-Core-Weight-Identity',json.dumps(inference_identity,separators=(',',':'),ensure_ascii=True))
                            if local_budget is not None:
                                self.send_header('X-AI-Core-Local-Token-Budget',json.dumps({'context_tokens':local_budget[0],'effective_max_tokens':local_budget[1]},separators=(',',':')))
                            self.send_header('Cache-Control','no-cache')
                            self.send_header('Connection','close')
                            self.end_headers()
                            self.close_connection = True
                            # Do not publish [DONE] until upstream reaches EOF.
                            # An error after a terminal marker must never look
                            # like a successful OpenAI-compatible completion.
                            total = 0
                            done = False
                            terminal_event = b''
                            pending_sse_event = b''
                            stream_error = None
                            while True:
                                try:
                                    chunk = response.read1(8192)
                                except (OSError, TimeoutError, ValueError,
                                        UpstreamHTTPException):
                                    stream_error = 'UPSTREAM_STREAM_INTERRUPTED'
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
                                    if data_lines == [b'data: [DONE]']:
                                        done = True
                                        terminal_event = event
                                    else:
                                        if metric_first_token_ms is None:
                                            for line in data_lines:
                                                try:
                                                    payload = json.loads(line[5:].strip())
                                                    choices = payload.get('choices', [])
                                                    token = any(isinstance(c, dict) and
                                                        isinstance(c.get('delta'), dict) and
                                                        bool(c['delta'].get('content'))
                                                        for c in choices)
                                                except (ValueError, AttributeError, TypeError):
                                                    token = False
                                                if token:
                                                    metric_first_token_ms = int(
                                                        (time.monotonic() - metric_started)*1000)
                                                    break
                                        self.wfile.write(event)
                                        self.wfile.flush()
                                if stream_error:
                                    break
                                if done and pending_sse_event.strip():
                                    stream_error = 'UPSTREAM_STREAM_AFTER_DONE'
                                    break
                            if stream_error or not done or pending_sse_event.strip():
                                code = stream_error or 'UPSTREAM_STREAM_INCOMPLETE'
                                self.wfile.write(('\n\nevent: error\ndata: ' +
                                    json.dumps({'error': {'code': code}}) +
                                    '\n\n').encode('utf-8'))
                            else:
                                self.wfile.write(terminal_event)
                            # A socket flush must succeed before counting a
                            # completed stream. A disconnected client is not
                            # an accepted response.
                            self.wfile.flush()
                            if not stream_error and done and not pending_sse_event.strip():
                                metric_success = response.status == 200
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
                            upstream = response.read(MAX_RESPONSE_BYTES+1)
                            if len(upstream) > MAX_RESPONSE_BYTES:
                                raise AdmissionError(502,'UPSTREAM_RESPONSE_TOO_LARGE')
                            # Do not turn a backend's malformed or truncated
                            # body into a successful OpenAI-compatible reply.
                            # Validate while the lease is still held, before
                            # emitting the client response headers.
                            if not response.getheader('Content-Type','').lower().split(';',1)[0].strip() == 'application/json':
                                raise AdmissionError(502,'UPSTREAM_JSON_CONTRACT_INVALID')
                            try:
                                decoded = json.loads(upstream.decode('utf-8'))
                            except (ValueError, UnicodeDecodeError) as error:
                                raise AdmissionError(502,'UPSTREAM_JSON_CONTRACT_INVALID') from error
                            if not isinstance(decoded,dict):
                                raise AdmissionError(502,'UPSTREAM_JSON_CONTRACT_INVALID')
                            # A syntactically valid JSON error or empty object
                            # cannot masquerade as successful inference.
                            if response.status == 200 and (
                                    not isinstance(decoded.get('choices'),list)
                                    or not decoded['choices']
                                    or not all(isinstance(choice,dict)
                                               for choice in decoded['choices'])):
                                raise AdmissionError(502,'UPSTREAM_COMPLETION_CONTRACT_INVALID')
                            if response.status == 200 and (practice_budget is not None or local_budget is not None):
                                usage = decoded.get('usage')
                                pt = usage.get('prompt_tokens') if isinstance(usage,dict) else None
                                ct = usage.get('completion_tokens') if isinstance(usage,dict) else None
                                context, limit = practice_budget if practice_budget is not None else local_budget
                                if (type(pt) is not int or type(ct) is not int or pt < 1 or ct < 1
                                        or pt + limit > context or ct > limit):
                                    raise AdmissionError(502,'STUDENT_PRACTICE_TOKEN_USAGE_MISMATCH' if practice_budget is not None else 'LOCAL_CHAT_TOKEN_USAGE_MISMATCH')
                            # Local DQ needs to distinguish a backend rejection from a
                            # Gate admission/validation failure without exposing raw
                            # backend diagnostics or treating a rejection as retryable.
                            if (client == 'debug-ai' and model in LOCAL_CHAT_MODELS
                                    and 400 <= response.status <= 599):
                                raise AdmissionError(response.status,'LOCAL_CHAT_UPSTREAM_REJECTED')
                            response_started = True
                            self.send_response(response.status)
                            self.send_header('Content-Type','application/json')
                            if response.status == 200 and inference_identity:
                                self.send_header('X-AI-Core-Weight-Identity',json.dumps(inference_identity,separators=(',',':'),ensure_ascii=True))
                            if response.status == 200 and local_budget is not None:
                                self.send_header('X-AI-Core-Local-Token-Budget',json.dumps({'context_tokens':local_budget[0],'effective_max_tokens':local_budget[1]},separators=(',',':')))
                            self.send_header('Content-Length',str(len(upstream)))
                            self.end_headers()
                            self.wfile.write(upstream)
                            self.wfile.flush()
                            metric_success = response.status == 200
                            usage = decoded.get('usage', {})
                            if isinstance(usage, dict):
                                ct = usage.get('completion_tokens')
                                if type(ct) is int and ct >= 0:
                                    metric_output_tokens = ct
                    finally:
                        conn.close()
            except AdmissionError as error:
                payload = {'error': {'code': error.code}}
                if local_token_diagnostic and error.code in ('LOCAL_CHAT_CONTEXT_INSUFFICIENT', 'LOCAL_CHAT_UPSTREAM_REJECTED'):
                    # Exact local counts only; never expose backend text or request content.
                    payload['token_budget'] = local_token_diagnostic
                send_inference_error(error.status, payload)
            except (ValueError,UnicodeDecodeError):
                send_inference_error(400, {'error':{'code':'BAD_REQUEST'}})
            except (OSError,TimeoutError,subprocess.TimeoutExpired,UpstreamHTTPException):
                # Before a response, retain the upstream error contract.
                # After response start (JSON or SSE), close the downstream
                # connection without emitting a second status or error body.
                send_inference_error(503, {'error':{'code':'UPSTREAM_UNAVAILABLE'}})
            finally:
                coordinator.record_inference(
                    metric_model, int((time.monotonic()-metric_started)*1000),
                    metric_success, first_token_ms=metric_first_token_ms,
                    output_tokens=metric_output_tokens)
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
                              restore_warm=policy.get('restore_warm',False))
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
