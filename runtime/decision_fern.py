"""Offline comparison with public DeepSeek-distilled fern; no activation."""
import hashlib
import json
import stat
from pathlib import Path
from .qwen_distillation import file_digest, HASH, MODEL
REPO="reoring/fern"
REVISION="7d2150283b341a79d5c6738c0cc50bf38d01c15f"
FILES={"README.md","chat_template.jinja","config.json","eval.json","generation_config.json",
       "model.safetensors","tokenizer.json","tokenizer_config.json","train_meta.json"}

def _candidate_snapshot(root):
    """Exact flat loader-visible closure already defined by the pinned manifest."""
    root=Path(root)
    def identity(s):
        return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
    try:
        before=root.lstat()
        entries=list(root.iterdir())
        if (not stat.S_ISDIR(before.st_mode)
                or {p.name for p in entries}!=FILES|{"public-candidate-manifest.json"}):
            raise ValueError("PUBLIC_FERN_ARTIFACT_SET_INVALID")
        files={}
        for path in entries:
            st=path.lstat()
            if not stat.S_ISREG(st.st_mode):
                raise ValueError("PUBLIC_FERN_ARTIFACT_SET_INVALID")
            files[path.name]=identity(st)
        after=root.lstat()
        if identity(after)!=identity(before):
            raise ValueError("PUBLIC_FERN_ARTIFACT_CHANGED")
        return identity(before),files
    except OSError as exc:
        raise ValueError("PUBLIC_FERN_ARTIFACT_SET_INVALID") from exc


def inspect_candidate(root, expected_manifest_sha256):
    root=Path(root); path=root/"public-candidate-manifest.json"
    if (not root.is_dir() or root.is_symlink() or not path.is_file() or path.is_symlink()
        or not isinstance(expected_manifest_sha256,str) or not HASH.fullmatch(expected_manifest_sha256)):
        raise ValueError("PUBLIC_FERN_MANIFEST_INVALID")
    snapshot=_candidate_snapshot(root)
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected_manifest_sha256:
        raise ValueError("PUBLIC_FERN_MANIFEST_INVALID")
    m=json.loads(raw); hashes=m.get("sha256")
    if (m.get("repo")!=REPO or m.get("revision")!=REVISION or m.get("base")!=MODEL
        or m.get("scope")!="PUBLIC_COMPARISON_NOT_ADOPTED" or m.get("license")!="apache-2.0"
        or m.get("teacher")!="DeepSeek-V4-Flash"
        or m.get("usage")!="personal_noncommercial_only_pending_data_rights"
        or not isinstance(hashes,dict) or set(hashes)!=FILES):
        raise ValueError("PUBLIC_FERN_IDENTITY_INVALID")
    for name,h in hashes.items():
        p=root/name
        if not isinstance(h,str) or not HASH.fullmatch(h) or p.is_symlink() or not p.is_file() or file_digest(p)!=h:
            raise ValueError("PUBLIC_FERN_ARTIFACT_INVALID")
    cfg=json.loads((root/"config.json").read_bytes())
    if cfg.get("model_type")!="qwen3_5_text" or "Qwen3_5ForCausalLM" not in cfg.get("architectures",[]):
        raise ValueError("PUBLIC_FERN_ARCHITECTURE_INVALID")
    if _candidate_snapshot(root)!=snapshot:
        raise ValueError("PUBLIC_FERN_ARTIFACT_CHANGED")
    return m

def render_rows(rows):
    from .decision_distillation import validate_row
    from .third_party.fern.prompting import render
    from .third_party.fern.schema import SystemOneRequest
    result=[]
    for row in rows:
        row=validate_row(row,training=False)
        kind,options=row["kind"],row["options"]
        q={"type":kind,"instructions":row["question"]}
        if kind=="choice":q["criteria"]={k:k for k in options}
        elif kind=="score":q["criteria"]=options
        req=SystemOneRequest.model_validate({"state":row["state"],"questions":{"q":q}})
        result.append(render(req.state,req.questions["q"]))
    return result

def predict(model, tokenizer, rows, *, fence, max_length=1024, max_batch_tokens=4096):
    import torch
    from .third_party.fern.student import prompt_text,label_token_ids,option_logits
    if (not callable(fence) or not isinstance(rows,list) or not 1<=len(rows)<=50
        or type(max_length) is not int or not 1<=max_length<=1024
        or type(max_batch_tokens) is not int or max_batch_tokens<1):
        raise ValueError("PUBLIC_FERN_BATCH_INVALID")
    fence()
    rendered=render_rows(rows)
    texts=[prompt_text(tokenizer,r) for r in rendered]
    tokenizer.padding_side="left"
    enc=tokenizer(texts,return_tensors="pt",padding=True,truncation=False)
    mask=enc["attention_mask"]
    if (mask.ndim!=2 or mask.shape[0]!=len(rows) or mask.shape[1]>max_length
        or mask.numel()>max_batch_tokens or not bool((mask.sum(1)>0).all())):
        raise ValueError("PUBLIC_FERN_FULL_CONTEXT_REQUIRED")
    labels=[[label_token_ids(tokenizer,lab) for lab in r.labels] for r in rendered]
    for opts in labels:
        flat=[i for v in opts for i in v]
        if len(set(flat))!=len(flat):raise ValueError("PUBLIC_FERN_LABEL_COLLISION")
    with torch.inference_mode():
        out=model(input_ids=enc["input_ids"],attention_mask=mask,logits_to_keep=1,use_cache=False)
        logits=out.logits
        if logits.ndim!=3 or logits.shape[:2]!=(len(rows),1):
            raise ValueError("PUBLIC_FERN_LOGITS_INVALID")
        result=[]
        for row,v in zip(rows,option_logits(logits[:, -1].float(),labels)):
            p=v.softmax(-1)
            if not torch.isfinite(p).all():raise ValueError("PUBLIC_FERN_NONFINITE_PREDICTION")
            result.append(p.flip(0).tolist() if row["kind"]=="noul" else p.tolist())
    fence()
    return result

def load_candidate(root, *, expected_manifest_sha256, fence, cpu_threads=3):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    if not callable(fence) or type(cpu_threads) is not int or not 1<=cpu_threads<=6:
        raise ValueError("PUBLIC_FERN_CPU_CONFIG_INVALID")
    fence()
    root=Path(root); snapshot=_candidate_snapshot(root)
    m=inspect_candidate(root,expected_manifest_sha256)
    if _candidate_snapshot(root)!=snapshot:
        raise ValueError("PUBLIC_FERN_ARTIFACT_CHANGED")
    torch.set_num_threads(cpu_threads)
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    model,info=AutoModelForCausalLM.from_pretrained(root,local_files_only=True,
        trust_remote_code=False,use_safetensors=True,dtype=torch.bfloat16,output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys","mismatched_keys","error_msgs")):
        raise ValueError("PUBLIC_FERN_WEIGHTS_INCOMPLETE")
    model.requires_grad_(False);model.eval()
    # Reject detectable source/closure drift without hashing the entire
    # model a second time. This is not a loaded-tensor attestation.
    if _candidate_snapshot(root)!=snapshot:
        raise ValueError("PUBLIC_FERN_ARTIFACT_CHANGED")
    fence()
    return tok,model,{"scope":m["scope"],"revision":m["revision"],"teacher":m["teacher"],"usage":m["usage"]}
