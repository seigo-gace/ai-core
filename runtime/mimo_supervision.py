"""Termination and checkpoint publication for one harness process.

The public pieces used here are ``filelock`` (MIT, pinned) for the checkpoint
lock, ``os.replace`` plus ``fsync`` for publication, ``resource.getrusage`` for
peak RSS, and the stdlib ``faulthandler`` for fatal traces. GNU ``timeout`` and
Docker's ``init`` (tini) stay outside this module. This is not an agent loop.
"""
from __future__ import annotations

from datetime import datetime, timezone
import faulthandler
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import tempfile
from typing import Any

from filelock import FileLock


class SupervisionInterrupt(BaseException):
    """Raised on SIGTERM so a broad ``except Exception`` cannot swallow it."""

    def __init__(self, signum: int) -> None:
        self.signum = signum
        super().__init__(signum)


def classify_harness_status(*, status: str | None, error_code: str | None) -> str:
    """Classify a finished harness receipt separately from process signal 137."""
    if status == "ModelQueryError" or error_code == "MIMO_STREAM_LENGTH_EXHAUSTED":
        return "model_query_error"
    if status == "Idle":
        return "normal"
    if status == "Interrupted":
        return "sigterm"
    return "unknown"


def classify_exit(
    *,
    returncode: int | None,
    elapsed_seconds: float | None = None,
    configured_timeout_seconds: float | None = None,
    term_observed: bool = False,
    memory_events: dict[str, int] | None = None,
) -> str:
    """Classify a finished process without inspecting a live container.

    The harness wall budget does not send SIGKILL. Exit 137 is ``sigkill``
    unless a cgroup OOM counter or a configured GNU timeout already matched.
    """
    events = memory_events or {}
    if any(int(events.get(key, 0) or 0) > 0 for key in ("oom", "oom_kill", "oom_group_kill")):
        return "oom_suspected"
    if returncode == 124:
        return "timeout"
    timed_out = (
        configured_timeout_seconds is not None
        and elapsed_seconds is not None
        and elapsed_seconds + 1 >= configured_timeout_seconds
        and returncode in (124, 137, 143)
    )
    if timed_out:
        return "timeout"
    if returncode == 143 or (term_observed and returncode != 137):
        return "sigterm"
    if returncode == 137:
        return "sigkill"
    if returncode == 0:
        return "normal"
    return "unknown"


def read_cgroup_memory(cgroup_dir: Path) -> dict[str, Any]:
    """Read cgroup v2 memory files. Missing files stay unavailable."""
    events_path = cgroup_dir / "memory.events"
    if not events_path.is_file():
        return {"available": False, "events": {}, "current": None, "peak": None}
    events: dict[str, int] = {}
    for line in events_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            events[parts[0]] = int(parts[1])
    observed: dict[str, Any] = {"available": True, "events": events, "current": None, "peak": None}
    for name in ("current", "peak"):
        path = cgroup_dir / f"memory.{name}"
        if path.is_file():
            text = path.read_text(encoding="utf-8").strip()
            observed[name] = int(text) if text.isdigit() else None
    return observed


def self_cgroup_dir() -> Path | None:
    try:
        lines = Path("/proc/self/cgroup").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        fields = line.split(":", 2)
        if len(fields) == 3 and fields[0] == "0":
            return Path("/sys/fs/cgroup") / fields[2].lstrip("/")
    return None


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Publish bytes by fsync, then rename into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def publish_checkpoint(
    directory: Path,
    *,
    step: int,
    patch: bytes,
    status: str,
    receipt_digest: str | None = None,
    verification_status: str = "unverified",
) -> dict[str, Any]:
    """Write one checkpoint and advance the manifest under a file lock."""
    directory.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(directory / ".checkpoint.lock"), timeout=5)
    with lock:
        manifest_path = directory / "manifest.json"
        previous = 0
        if manifest_path.is_file():
            previous = int(json.loads(manifest_path.read_text(encoding="utf-8")).get("generation", 0))
        generation = previous + 1
        patch_name = f"step-{step:04d}.patch"
        status_name = f"step-{step:04d}.status"
        patch_path = directory / patch_name
        if not (patch_path.is_file() and patch_path.read_bytes() == patch):
            atomic_write_bytes(patch_path, patch)
        atomic_write_text(directory / status_name, status)
        digest = hashlib.sha256(patch).hexdigest()
        status_digest = hashlib.sha256(status.encode("utf-8")).hexdigest()
        manifest = {
            "schema": "ai-core.mimo-checkpoint-manifest/v1",
            "generation": generation,
            "step": step,
            "step_index": step,
            "bytes": len(patch),
            "patch_sha256": digest,
            "status_sha256": status_digest,
            "written_at": datetime.now(timezone.utc).isoformat(),
            "patch": patch_name,
            "status": status_name,
            "receipt_digest": receipt_digest,
            "verification_status": verification_status,
        }
        raw = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
        atomic_write_text(manifest_path, raw)
        atomic_write_text(directory / f"step-{step:04d}.manifest.json", raw)
        return {
            "step": step,
            "bytes": len(patch),
            "patch": str(directory / patch_name),
            "status": str(directory / status_name),
            "patch_sha256": digest,
            "status_sha256": status_digest,
            "generation": generation,
            "manifest": str(manifest_path),
            "manifest_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
            "written_at": manifest["written_at"],
        }


def supervision_fields(
    *,
    reason: str,
    returncode: int | None,
    signum: int | None,
    started_at: str | None,
    finished_at: str | None,
    checkpoint: dict[str, Any] | None = None,
    cgroup_dir: Path | None = None,
    signal_received_at: str | None = None,
    receipt_write_started_at: str | None = None,
) -> dict[str, Any]:
    """Record the fields needed to tell timeout, OOM, SIGTERM, and SIGKILL apart."""
    if cgroup_dir is None:
        cgroup_dir = self_cgroup_dir()
    memory = read_cgroup_memory(cgroup_dir) if cgroup_dir is not None else {
        "available": False, "events": {}, "current": None, "peak": None,
    }
    return {
        "schema": "ai-core.mimo-supervision/v1",
        "exit_code": returncode,
        "signal": signum,
        "exit_reason": reason,
        "started_at": started_at,
        "finished_at": finished_at,
        "signal_received_at": signal_received_at,
        "receipt_write_started_at": receipt_write_started_at,
        "pid": os.getpid(),
        "peak_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "cgroup_memory": memory,
        "checkpoint_generation": None if checkpoint is None else checkpoint.get("generation"),
        "checkpoint_patch_sha256": None if checkpoint is None else checkpoint.get("patch_sha256"),
        "checkpoint_manifest_sha256": None if checkpoint is None else checkpoint.get("manifest_sha256"),
    }


def install_sigterm_receipt(receipt_path: Path, checkpoint_dir: Path, patch: bytes) -> None:
    """On SIGTERM, publish one checkpoint and a receipt, then exit 143."""
    faulthandler.enable(all_threads=False)
    started_at = datetime.now(timezone.utc).isoformat()

    def _handler(signum: int, _frame: object) -> None:
        signal_received_at = datetime.now(timezone.utc).isoformat()
        record = publish_checkpoint(
            checkpoint_dir,
            step=1,
            patch=patch,
            status="sigterm\n",
            verification_status="not_run",
        )
        finished_at = datetime.now(timezone.utc).isoformat()
        receipt_write_started_at = datetime.now(timezone.utc).isoformat()
        payload = {
            "schema": "ai-core.mimo-harness-receipt/v1",
            "status": "Interrupted",
            "supervision": supervision_fields(
                reason="sigterm",
                returncode=128 + signum,
                signum=signum,
                started_at=started_at,
                finished_at=finished_at,
                checkpoint=record,
                signal_received_at=signal_received_at,
                receipt_write_started_at=receipt_write_started_at,
            ),
            "candidate_checkpoints": [record],
        }
        atomic_write_text(receipt_path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _handler)
