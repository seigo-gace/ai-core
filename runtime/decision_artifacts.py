"""Immutable decision candidate export/readback under the existing Core owner.

The base SFT adapter must come from the owner-selected generation. These
functions do not select/promote a candidate, grant a lease, or create an API.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile

from .adapter_evaluation import AdapterTarget, verify_loaded_adapter
from .qwen_distillation import MODEL, HASH, REV, adapter_digest, digest, file_digest, _fsync_dir
from .third_party.trainjev.modeling import VERBALIZER_IDS

FILES = ("adapter_config.json", "adapter_model.safetensors", "decision_head.safetensors")
SCHEMA = "gace.decision-candidate/v1"


def _sha(value):
    return isinstance(value, str) and HASH.fullmatch(value) is not None


def apply_base_adapter(model, target, *, revision, fence):
    """Use the existing exact PEFT tensor readback before offline merging.

    The caller is responsible for obtaining the adopted SFT AdapterTarget from
    the existing owner. Never mutate the resident inference model.
    """
    if target is None:
        return model
    if not isinstance(target, AdapterTarget) or (target.model, target.revision) != (MODEL, revision):
        raise ValueError("DECISION_BASE_ADAPTER_IDENTITY_MISMATCH")
    from peft import PeftModel

    fence()
    target.validate()
    model = PeftModel.from_pretrained(model, target.path, is_trainable=False,
                                      autocast_adapter_dtype=False)
    if verify_loaded_adapter(model, target) != target.artifact_sha256:
        raise ValueError("DECISION_BASE_ADAPTER_ARTIFACT_MISMATCH")
    fence()
    return model.merge_and_unload(safe_merge=True)


def _head_tensors(head):
    import torch

    weight, bias = head.weight.detach().cpu().contiguous(), head.bias.detach().cpu().contiguous()
    if (weight.ndim != 2 or weight.shape[0] != len(VERBALIZER_IDS)
            or tuple(bias.shape) != (len(VERBALIZER_IDS),)
            or weight.dtype != torch.float32 or bias.dtype != torch.float32
            or not torch.isfinite(weight).all() or not torch.isfinite(bias).all()):
        raise ValueError("DECISION_HEAD_TENSORS_INVALID")
    return {"weight": weight, "bias": bias}


def _candidate_files(root):
    hashes = {}
    for name in FILES:
        path = root / name
        if not path.is_file() or path.is_symlink():
            raise ValueError("DECISION_CANDIDATE_FILE_INVALID")
        hashes[name] = file_digest(path)
    return hashes


def publish_candidate(body, head, *, writer, train_result, output_dir, revision,
                      base_manifest_sha256, base_adapter=None, projection_digest,
                      dispatch_packet_digest=None, dev_report=None):
    """Publish only after actual optimizer steps, under the existing writer.

    The reserved run path is the existing owner run path. No TRAINED/ACTIVE
    receipt is forged: this is an unadopted decision-specific artifact.
    """
    from safetensors.torch import save_file
    from .training_writer import TrainingWriter
    from .run_teacher_sft_v1 import run_paths

    if not isinstance(writer, TrainingWriter) or writer.model != "qwen35":
        raise ValueError("DECISION_TRAINING_WRITER_REQUIRED")
    record = writer.record
    def fence():
        if writer.assert_current(record["writer_id"], record["epoch"]) is not True:
            raise ValueError("DECISION_STALE_WRITER")
    fence()
    root = Path(output_dir)
    if (root != run_paths(record["run_id"], model_key="qwen35")[0]
            or not root.parent.is_dir() or root.parent.is_symlink()
            or root.exists() or root.is_symlink()):
        raise ValueError("DECISION_CANDIDATE_PATH_INVALID")
    if (not isinstance(revision, str) or not REV.fullmatch(revision)
            or not _sha(base_manifest_sha256) or not _sha(projection_digest)):
        raise ValueError("DECISION_CANDIDATE_BINDING_INVALID")
    prior = None
    if base_adapter is not None:
        if not isinstance(base_adapter, AdapterTarget) or (base_adapter.model, base_adapter.revision) != (MODEL, revision):
            raise ValueError("DECISION_BASE_ADAPTER_IDENTITY_MISMATCH")
        base_adapter.validate()
        prior = base_adapter.artifact_sha256
    params = [("body." + n, p) for n, p in body.named_parameters() if p.requires_grad]
    if not params or not all("lora_" in n for n, _ in params):
        raise ValueError("DECISION_LORA_TARGET_INVALID")
    params.extend(("head." + n, p) for n, p in head.named_parameters())
    if (not isinstance(train_result, dict) or type(train_result.get("steps")) is not int
            or train_result["steps"] <= 0 or train_result.get("weights_sha256") != adapter_digest(params)):
        raise ValueError("DECISION_CANDIDATE_TRAINING_MISMATCH")
    stage = Path(tempfile.mkdtemp(prefix=".decision-", dir=root.parent))
    try:
        for config in body.peft_config.values():
            config.base_model_name_or_path, config.revision = MODEL, revision
        body.save_pretrained(stage, safe_serialization=True)
        save_file(_head_tensors(head), str(stage / FILES[2]))
        hashes = _candidate_files(stage)
        manifest = {"schema": SCHEMA, "model": MODEL, "revision": revision,
                    "base_manifest_sha256": base_manifest_sha256, "base_adapter_sha256": prior,
                    "projection_digest": projection_digest, "owner_run_id": record["run_id"],
                    "dispatch_packet_digest": dispatch_packet_digest, "dev_report": dev_report,
                    "owner_binding_sha256": record["binding_sha256"], "generation": record["epoch"],
                    "artifact_sha256": hashes, "weights_sha256": train_result["weights_sha256"],
                    "steps": train_result["steps"], "verbalizer_ids": VERBALIZER_IDS,
                    "production_adopted": False}
        if "optimizer_checkpoint" in train_result:
            reference = train_result["optimizer_checkpoint"]
            if (not isinstance(reference, dict) or reference.get("step") != train_result["steps"]
                    or type(reference.get("epoch")) is not int
                    or not 0 < reference["epoch"] <= record["epoch"]
                    or (reference["epoch"] == record["epoch"] and reference.get("writer_id") != record["writer_id"])):
                raise ValueError("DECISION_CANDIDATE_OPTIMIZER_BINDING_INVALID")
            manifest["optimizer_checkpoint"] = reference
        (stage / "decision-result.json").write_text(json.dumps(manifest, sort_keys=True, allow_nan=False)+"\n",
                                                    encoding="utf-8")
        for path in stage.iterdir():
            if not path.is_file() or path.is_symlink():
                raise ValueError("DECISION_CANDIDATE_FILE_INVALID")
            path.chmod(0o600)
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
        _fsync_dir(stage)
        fence()
        if root.exists() or root.is_symlink():
            raise ValueError("DECISION_CANDIDATE_PATH_INVALID")
        os.rename(stage, root)
        _fsync_dir(root.parent)
        fence()
        return {**manifest, "manifest_sha256": file_digest(root / "decision-result.json")}
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def read_candidate(root, *, expected_manifest_sha256, revision, base_manifest_sha256,
                   base_adapter_sha256=None):
    """Read actual files, not a self-reported candidate identity."""
    root = Path(root)
    manifest_file = root / "decision-result.json"
    if (not root.is_dir() or root.is_symlink() or not manifest_file.is_file()
            or manifest_file.is_symlink() or not _sha(expected_manifest_sha256)
            or file_digest(manifest_file) != expected_manifest_sha256):
        raise ValueError("DECISION_CANDIDATE_MANIFEST_MISMATCH")
    manifest = json.loads(manifest_file.read_bytes())
    if (manifest.get("schema") != SCHEMA or manifest.get("model") != MODEL
            or manifest.get("revision") != revision or manifest.get("base_manifest_sha256") != base_manifest_sha256
            or manifest.get("base_adapter_sha256") != base_adapter_sha256
            or manifest.get("verbalizer_ids") != VERBALIZER_IDS
            or manifest.get("production_adopted") is not False
            or manifest.get("artifact_sha256") != _candidate_files(root)):
        raise ValueError("DECISION_CANDIDATE_IDENTITY_MISMATCH")
    target = AdapterTarget(root, MODEL, revision, digest({n:manifest["artifact_sha256"][n] for n in FILES[:2]}))
    target.validate()
    return manifest, target


def load_decision_head(head, root, manifest):
    """Load the separately saved decision tensor pair with exact shape checks."""
    import torch
    from safetensors.torch import load_file

    path = Path(root) / FILES[2]
    if path.is_symlink() or file_digest(path) != manifest["artifact_sha256"][FILES[2]]:
        raise ValueError("DECISION_HEAD_ARTIFACT_MISMATCH")
    tensors = load_file(str(path), device="cpu")
    expected = _head_tensors(head)
    if set(tensors) != set(expected) or any(tensors[n].shape != expected[n].shape
            or tensors[n].dtype != expected[n].dtype or not torch.isfinite(tensors[n]).all() for n in expected):
        raise ValueError("DECISION_HEAD_TENSORS_INVALID")
    with torch.no_grad():
        head.weight.copy_(tensors["weight"])
        head.bias.copy_(tensors["bias"])
    if file_digest(path) != manifest["artifact_sha256"][FILES[2]]:
        raise ValueError("DECISION_HEAD_ARTIFACT_MISMATCH")
