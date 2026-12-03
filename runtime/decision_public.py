"""Local, pinned public decision adapter comparison. Not a DeepSeek-trained candidate."""
from __future__ import annotations
import json
import math
from pathlib import Path
from .qwen_distillation import MODEL, REV, HASH, file_digest, verify_checkpoint
from .third_party.trainjev.modeling import DecisionHead, VERBALIZER_IDS, check_verbalizers

REPO="shibing624/train-jev-4b-lora"
REQUIRED={"adapter_config.json","adapter_model.safetensors","head.pt"}
ALLOWED=REQUIRED|{"calibration.json","LICENSE","THIRD_PARTY_ATTRIBUTIONS.txt",
                  "release_manifest.json","training_recipe.json","README.md"}

def inspect_public_candidate(root, *, expected_manifest_sha256, expected_revision, base_revision):
    """Verify the artifact downloaded from the pinned public Hub revision."""
    root=Path(root); path=root/"public-candidate-manifest.json"
    if (not root.is_dir() or root.is_symlink() or not path.is_file() or path.is_symlink()
            or not isinstance(expected_manifest_sha256,str) or not HASH.fullmatch(expected_manifest_sha256)
            or file_digest(path)!=expected_manifest_sha256):
        raise ValueError("PUBLIC_DECISION_MANIFEST_INVALID")
    m=json.loads(path.read_bytes())
    hashes=m.get("sha256")
    if (m.get("repo")!=REPO or m.get("revision")!=expected_revision
            or not isinstance(expected_revision,str) or not REV.fullmatch(expected_revision)
            or m.get("scope")!="PUBLIC_COMPARISON_NOT_ADOPTED" or m.get("license")!="apache-2.0"
            or not isinstance(hashes,dict) or not REQUIRED<=set(hashes)<=ALLOWED):
        raise ValueError("PUBLIC_DECISION_IDENTITY_INVALID")
    for name,sha in hashes.items():
        p=root/name
        if not isinstance(sha,str) or not HASH.fullmatch(sha) or p.is_symlink() or not p.is_file() or file_digest(p)!=sha:
            raise ValueError("PUBLIC_DECISION_ARTIFACT_INVALID")
    cfg=json.loads((root/"adapter_config.json").read_bytes())
    if cfg.get("base_model_name_or_path")!=MODEL or cfg.get("revision")!=m.get("base_revision"):
        raise ValueError("PUBLIC_DECISION_BASE_INVALID")
    declared=m.get("base_revision")
    if declared is not None and declared!=base_revision:
        raise ValueError("PUBLIC_DECISION_BASE_REVISION_MISMATCH")
    return m, "MATCH" if declared else "UPSTREAM_REVISION_UNSPECIFIED"

def read_public_head(root,manifest,hidden_size):
    """Only tensor-safe loading; no remote code or unrestricted pickle."""
    import torch
    path=Path(root)/"head.pt"
    if path.is_symlink() or file_digest(path)!=manifest["sha256"]["head.pt"]:
        raise ValueError("PUBLIC_DECISION_HEAD_HASH_INVALID")
    sd=torch.load(path,map_location="cpu",weights_only=True)
    if (not isinstance(sd,dict) or list(sd.get("verbalizer_ids",[]))!=VERBALIZER_IDS
            or not all(isinstance(sd.get(k),torch.Tensor) for k in ("weight","bias"))
            or tuple(sd["weight"].shape)!=(24,hidden_size) or tuple(sd["bias"].shape)!=(24,)
            or any(sd[k].dtype!=torch.float32 or not torch.isfinite(sd[k]).all() for k in ("weight","bias"))):
        raise ValueError("PUBLIC_DECISION_HEAD_INVALID")
    if file_digest(path)!=manifest["sha256"]["head.pt"]:
        raise ValueError("PUBLIC_DECISION_HEAD_HASH_INVALID")
    return sd["weight"],sd["bias"]

def load_public_comparison(root, *, expected_manifest_sha256, expected_revision,
                           checkpoint_dir, checkpoint_revision, checkpoint_sha256,
                           fence, cpu_threads=6, dtype="float32"):
    """A caller with an existing resource lease can load a temporary comparison model."""
    import torch
    from transformers import AutoTokenizer,Qwen3_5ForCausalLM
    from peft import PeftModel,get_peft_model_state_dict
    from safetensors.torch import load_file
    if type(cpu_threads) is not int or not 1<=cpu_threads<=6 or dtype not in ("float32","bfloat16"):
        raise ValueError("PUBLIC_DECISION_CPU_CONFIG_INVALID")
    fence()
    root=Path(root)
    m,status=inspect_public_candidate(root,expected_manifest_sha256=expected_manifest_sha256,
        expected_revision=expected_revision,base_revision=checkpoint_revision)
    verify_checkpoint(Path(checkpoint_dir),checkpoint_revision,checkpoint_sha256,MODEL)
    torch.set_num_threads(cpu_threads)
    tok=AutoTokenizer.from_pretrained(checkpoint_dir,local_files_only=True,trust_remote_code=False)
    check_verbalizers(tok)
    model,info=Qwen3_5ForCausalLM.from_pretrained(checkpoint_dir,local_files_only=True,
        use_safetensors=True,dtype=getattr(torch,dtype),output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys","mismatched_keys","error_msgs")):
        raise ValueError("PUBLIC_DECISION_BASE_INCOMPLETE")
    head=DecisionHead(model.get_output_embeddings().weight[VERBALIZER_IDS])
    w,b=read_public_head(root,m,head.weight.shape[1])
    with torch.no_grad():
        head.weight.copy_(w);head.bias.copy_(b)
    body=model.model;body.config.use_cache=False;del model
    saved=load_file(str(root/"adapter_model.safetensors"),device="cpu")
    # Match the actual saved adapter precision, rather than silently casting
    # fp32 LoRA tensors to the lower-memory bf16 backbone.
    dtypes={v.dtype for v in saved.values()}
    if dtypes not in ({torch.float32},{torch.bfloat16},{torch.float16}):
        raise ValueError("PUBLIC_DECISION_LORA_DTYPE_UNSUPPORTED")
    body=PeftModel.from_pretrained(body,root,is_trainable=False,
        autocast_adapter_dtype=dtypes=={torch.float32},local_files_only=True)
    actual=get_peft_model_state_dict(body,adapter_name="default")
    if not saved or set(saved)!=set(actual) or any(
        saved[k].dtype!=actual[k].dtype or saved[k].shape!=actual[k].shape
        or not torch.equal(saved[k],actual[k].detach().cpu()) for k in saved):
        raise ValueError("PUBLIC_DECISION_LORA_TENSOR_MISMATCH")
    body.requires_grad_(False);head.requires_grad_(False)
    body.eval();head.eval()
    temps={"noul":1.0,"choice":1.0,"score":1.0}
    if "calibration.json" in m["sha256"]:
        temps=json.loads((root/"calibration.json").read_bytes())["per_kind"]
        if set(temps)!={"noul","choice","score"} or any(
            type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in temps.values()):
            raise ValueError("PUBLIC_DECISION_CALIBRATION_INVALID")
    inspect_public_candidate(root,expected_manifest_sha256=expected_manifest_sha256,
        expected_revision=expected_revision,base_revision=checkpoint_revision)
    fence()
    return tok,body,head,temps,{"scope":"PUBLIC_COMPARISON_NOT_ADOPTED","revision":expected_revision,
                              "base_revision_status":status}
