"""KB RPC on the existing private training-owner Unix socket.

Windows initiates the already configured, host-key-verified SSH connection.
The fixed remote command relays stdio to the existing owner; no listener,
credential, dataset approval, or alternative trainer is introduced.
"""
import json
import os
from pathlib import Path
import select
import socket
import sys
import threading
import uuid

if __package__:
    from .model_gate import AdmissionError
    from .training_control import require
else:
    from model_gate import AdmissionError
    from training_control import require

SCHEMA = "gace.kb.owner-transport/v1"
MAX_FRAME = 16 * 1024 * 1024
TIMEOUT = 120
OPS = {
    "probe": 0,
    "prepare_formal_batch": 3,
    "read_authorized_verified_batch": 1,
    "read_dev_holdout": 2,
    "read_kb_consumption": 1,
    "record_kb_consumption": 2,
    "read_auto_coverage": 1,
    "read_next_formal_replay": 3,
    "read_next_native_training": 1,
    "read_next_native_training_interleaved": 1,
    "read_next_native_training_alternate": 2,
    "read_consumed_student_practice": 3,
    "read_selected_student_practice": 3,
    "register_teacher_candidate": 1,
    "read_teacher_case_input": 3,
    "read_direct_teacher_case_input": 5,
    "read_case_teacher_rubric": 1,
    "read_case_teacher_feedback": 1,
    "evaluate_case_teacher_candidate": 1,
}


def read_frame(stream):
    raw = stream.readline(MAX_FRAME + 1)
    require(0 < len(raw) <= MAX_FRAME and raw.endswith(b"\n"),
            "TRAINING_KB_FRAME_INVALID", 503)
    try:
        value = json.loads(raw)
    except (ValueError, UnicodeError) as exc:
        raise AdmissionError(503, "TRAINING_KB_FRAME_INVALID") from exc
    require(isinstance(value, dict), "TRAINING_KB_FRAME_INVALID", 503)
    return value


def write_frame(stream, value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode() + b"\n"
    require(len(raw) <= MAX_FRAME, "TRAINING_KB_FRAME_TOO_LARGE", 503)
    stream.write(raw)
    stream.flush()


def validate_call(op, args):
    require(isinstance(op, str) and op in OPS and isinstance(args, list)
            and len(args) == OPS[op], "TRAINING_KB_OPERATION_INVALID", 422)


class KBSession:
    """Exactly one authenticated peer and one in-flight call.

    The existing owner socket authenticates the peer UID. The session never
    issues a grant. Disconnects fail the current call, with no auto replay.
    """
    def __init__(self):
        self.lock = threading.RLock()
        self.peer = None

    def _drop(self, peer):
        if self.peer is peer:
            self.peer = None
        peer[3].set()
        try:
            peer[0].shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def attach(self, sock, reader, writer):
        peer = (sock, reader, writer, threading.Event())
        with self.lock:
            require(self.peer is None, "TRAINING_KB_SESSION_ALREADY_CONNECTED", 409)
            sock.settimeout(TIMEOUT)
            self.peer = peer
            try:
                write_frame(writer, {"schema": SCHEMA, "state": "READY"})
            except BaseException:
                self._drop(peer)
                raise
        try:
            while not peer[3].wait(.25):
                # Only the owner sends requests; unsolicited bytes are invalid.
                # The same lock excludes concurrent reads by invoke().
                with self.lock:
                    if self.peer is not peer:
                        return
                    if select.select([sock], [], [], 0)[0]:
                        return
        finally:
            with self.lock:
                self._drop(peer)

    def invoke(self, op, args):
        validate_call(op, args)
        with self.lock:
            peer = self.peer
            require(peer is not None, "TRAINING_KB_SESSION_UNAVAILABLE", 503)
            ident = uuid.uuid4().hex
            try:
                write_frame(peer[2], {"schema": SCHEMA, "id": ident, "op": op, "args": args})
                reply = read_frame(peer[1])
                # The KB owner needs the installed Core normalizer while
                # composing the snapshot. One nested read-only operation is
                # bound to this exact in-flight batch, not a public RPC.
                if reply.get("kind") == "normalize_rows":
                    require(op in ("prepare_formal_batch", "read_authorized_verified_batch")
                            and set(reply) == {"schema", "id", "kind", "args"}
                            and reply["schema"] == SCHEMA and reply["id"] == ident
                            and isinstance(reply["args"], list) and len(reply["args"]) == 2,
                            "TRAINING_KB_NORMALIZE_INVALID", 503)
                    # Production owner is started as runtime/training_owner.py
                    # (top-level imports), while the worker uses package imports.
                    if __package__:
                        from .qwen_distillation import validate_examples, DistillationError
                    else:
                        from qwen_distillation import validate_examples, DistillationError
                    try:
                        normalized = validate_examples(*reply["args"])
                        result = {"ok": True, "result": normalized}
                    except (DistillationError, TypeError, ValueError):
                        result = {"ok": False, "error": "NORMALIZATION_DENIED"}
                    write_frame(peer[2], {"schema": SCHEMA, "id": ident,
                                          "kind": "normalize_result", **result})
                    reply = read_frame(peer[1])
                require(reply.get("schema") == SCHEMA and reply.get("id") == ident,
                        "TRAINING_KB_RESPONSE_MISMATCH", 503)
                if set(reply) == {"schema", "id", "ok", "result"} and reply["ok"] is True:
                    return reply["result"]
                require(set(reply) == {"schema", "id", "ok", "error"}
                        and reply["ok"] is False and (reply["error"] == "OWNER_DENIED"
                            or (op in ("read_authorized_verified_batch", "read_dev_holdout")
                                and reply["error"] == "FRAME_TOO_LARGE")
                            or (op == "evaluate_case_teacher_candidate" and reply["error"] in
                                ("CASE_EVAL_USER_WORK_ACTIVE","CASE_EVAL_INDEPENDENT_REVIEWER_UNAVAILABLE"))
                            or (op in ("read_case_teacher_rubric","evaluate_case_teacher_candidate")
                                and reply["error"] == "CASE_EVAL_RUBRIC_NOT_AVAILABLE")),
                        "TRAINING_KB_RESPONSE_INVALID", 503)
            except (OSError, ValueError, TypeError, AdmissionError) as exc:
                self._drop(peer)
                raise AdmissionError(503, "TRAINING_KB_OUTCOME_UNKNOWN") from exc
            if reply["error"] in ("CASE_EVAL_USER_WORK_ACTIVE","CASE_EVAL_INDEPENDENT_REVIEWER_UNAVAILABLE",
                                   "CASE_EVAL_RUBRIC_NOT_AVAILABLE"):
                # Exact case-local pending outcome only. No grant or replay.
                raise AdmissionError(409, reply["error"])
            if reply["error"] == "FRAME_TOO_LARGE":
                # Known read-only capacity rejection, not rights denial and
                # not an ambiguous transport outcome. Do not retry or truncate.
                raise AdmissionError(413, "TRAINING_KB_FRAME_TOO_LARGE")
            raise AdmissionError(403, "TRAINING_KB_OWNER_DENIED")


def _socket(folder, uid):
    if __package__:
        from .training_owner import OwnerClient, peer_uid
    else:
        from training_owner import OwnerClient, peer_uid
    import stat
    client = OwnerClient(folder, uid)
    st = client.path.lstat()
    require(stat.S_ISSOCK(st.st_mode) and st.st_uid == uid and not st.st_mode & 0o077,
            "TRAINING_OWNER_SOCKET_INVALID", 503)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.settimeout(TIMEOUT + 10)
        sock.connect(str(client.path))
        require(peer_uid(sock) == uid, "TRAINING_OWNER_PEER_INVALID", 503)
        return sock
    except BaseException:
        sock.close()
        raise


def call(folder, uid, op, *args):
    if __package__:
        from .training_owner import write_message
    else:
        from training_owner import write_message
    if op == "record_kb_consumption":
        require(len(args) == 1 and isinstance(args[0], dict),
                "TRAINING_KB_OPERATION_INVALID", 422)
    else:
        validate_call(op, list(args))
    with _socket(folder, uid) as sock, sock.makefile("rwb") as stream:
        write_message(stream, {"op": "kb_call", "operation": op, "args": list(args)})
        result = read_frame(stream)
        if set(result) == {"status", "error"}:
            require(type(result["status"]) is int and 400 <= result["status"] <= 599
                    and isinstance(result["error"], str), "TRAINING_KB_RESPONSE_INVALID", 503)
            raise AdmissionError(result["status"], result["error"])
        require(set(result) == {"result"}, "TRAINING_KB_RESPONSE_INVALID", 503)
        return result["result"]


def compose_readers(folder, uid, *, read_job):
    """Connect real Core job/receipt readers to the existing KB owner.

    The supplied job reader remains the existing pinned approval authority.
    No fallback to caller rows or an unverified packet is allowed.
    """
    require(callable(read_job), "TRAINING_FORMAL_OWNER_NOT_CONNECTED", 503)
    def record(binding):
        # The existing owner server independently derives the actual TRAINED
        # receipt. A local RPC caller cannot supply a purported receipt.
        return call(folder, uid, "record_kb_consumption", binding)
    return {
        "read_job": read_job,
        "read_authorized_verified_batch": lambda job: call(folder, uid, "read_authorized_verified_batch", job),
        "read_dev_holdout": lambda version, digest: call(folder, uid, "read_dev_holdout", version, digest),
        "read_kb_consumption": lambda binding: call(folder, uid, "read_kb_consumption", binding),
        "record_kb_consumption": record,
        "read_auto_coverage": lambda need: call(folder, uid, "read_auto_coverage", need),
    }


def bridge_stdio(folder=Path("/run/ai-core"), *, stdin=None, stdout=None, probe=False):
    """Fixed SSH remote command, no command execution from the RPC payload."""
    if __package__:
        from .training_owner import write_message
    else:
        from training_owner import write_message
    stdin = sys.stdin.buffer if stdin is None else stdin
    stdout = sys.stdout.buffer if stdout is None else stdout
    uid = os.geteuid()
    try:
        sock = _socket(folder, uid)
    except (FileNotFoundError, ConnectionRefusedError, TimeoutError):
        # Owner recreation can temporarily remove the socket or leave a
        # non-listening socket. No RPC was dispatched; the existing KB
        # supervisor may reconnect. Do not reinterpret UID/mode/admission
        # failures as transient or expose a traceback for expected startup.
        write_frame(stdout, {"schema": SCHEMA, "state": "REJECTED",
                             "error": "TRAINING_KB_SESSION_UNAVAILABLE"})
        return 1
    with sock, sock.makefile("rwb") as stream:
        write_message(stream, {"op": "kb_session", "schema": SCHEMA})
        ready = read_frame(stream)
        if (set(ready) == {"status", "error"} and type(ready["status"]) is int
                and 400 <= ready["status"] <= 599):
            # Only fixed owner admission codes may cross the handshake. Do
            # not print tracebacks or expose arbitrary owner error content.
            code = ready["error"]
            allowed = ("TRAINING_KB_SESSION_ALREADY_CONNECTED",
                       "TRAINING_KB_SESSION_NOT_CONFIGURED",
                       "TRAINING_OWNER_PEER_INVALID",
                       "TRAINING_OWNER_PROTOCOL_INVALID")
            if code not in allowed:
                code = "TRAINING_KB_SESSION_UNAVAILABLE"
            write_frame(stdout, {"schema": SCHEMA, "state": "REJECTED", "error": code})
            return 1
        require(ready == {"schema": SCHEMA, "state": "READY"},
                "TRAINING_KB_SESSION_UNAVAILABLE", 503)
        write_frame(stdout, ready)
        # An idle admitted SSH session may wait indefinitely for a real job.
        # The owner still imposes a timeout on each individual RPC.
        sock.settimeout(None)
        if probe:
            # The probe traverses the real owner socket, not a simulated response.
            results = []
            def check():
                try:
                    results.append(call(folder, uid, "probe"))
                finally:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
            thread = threading.Thread(target=check, daemon=True)
            thread.start()
        try:
            while True:
                # The SSH caller can disappear while the owner is idle.
                # Waiting on only the owner socket strands a dead peer until
                # the next RPC, rejecting a replacement connection. A KB
                # reply is legal only after a request; idle stdin readiness
                # therefore means EOF or unsolicited input, neither is a
                # valid session. Close only this bridge, never another peer.
                readable, _, _ = select.select([sock, stdin], [], [])
                if stdin in readable:
                    return 1
                value = read_frame(stream)
                write_frame(stdout, value)
                write_frame(stream, read_frame(stdin))
        except (OSError, AdmissionError):
            if not probe:
                raise
        if probe:
            thread.join(timeout=TIMEOUT)
            require(len(results) == 1 and isinstance(results[0], dict)
                    and results[0].get("schema") == SCHEMA,
                    "TRAINING_KB_PROBE_FAILED", 503)
            return 0


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Existing owner KB SSH stdio bridge")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    raise SystemExit(bridge_stdio(probe=args.probe))
