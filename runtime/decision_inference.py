"""Reuse train-jev's scoring primitives for a resident decision candidate.

No separate scheduler, download, training, adoption or public listener. The
existing AI Core resource owner must retain its lease while this object lives.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

from .decision_distillation import (DecisionHead, VERBALIZER_IDS, check_verbalizers,
    configure_decision_cpu_threads, enable_frozen_bf16_cpu_projection,
    prepare_batch, predict_prepared_cpu)
from .decision_artifacts import read_candidate, load_decision_head
from .adapter_evaluation import verify_loaded_adapter
from .qwen_distillation import MODEL, file_digest, verify_checkpoint
from .third_party.trainjev.data import micro_batches


class DecisionInference:
    """One resident, verified model; exact token deduplication and bounded batches."""

    def __init__(self, tokenizer, body, head, *, fence, max_length=2048,
                 max_batch_tokens=2048):
        if (not callable(fence) or type(max_length) is not int
                or not 1<=max_length<=8192 or type(max_batch_tokens) is not int
                or max_batch_tokens<max_length):
            raise ValueError("DECISION_INFERENCE_CONFIG_INVALID")
        self.tokenizer, self.body, self.head = tokenizer, body, head
        self.fence, self.max_length, self.max_batch_tokens = fence,max_length,max_batch_tokens
        self.lock=threading.Lock()
        self.body.eval();self.head.eval()

    def predict(self, rows):
        if not isinstance(rows,list) or not 1<=len(rows)<=256:
            raise ValueError("DECISION_INFERENCE_ROW_LIMIT")
        with self.lock:
            self.fence()
            rows, ids=prepare_batch(self.tokenizer,rows,max_length=self.max_length,
                max_batch_tokens=self.max_length*len(rows),training=False)
            # Kind and option count remain part of the readout identity.
            unique={}; refs=[]; payload=[]
            for row,seq in zip(rows,ids):
                key=(row["kind"],len(row["options"]),tuple(seq))
                if key not in unique:
                    unique[key]=len(payload);payload.append((row,seq))
                refs.append(unique[key])
            values=[None]*len(payload)
            groups=micro_batches([(len(seq),i) for i,(_,seq) in enumerate(payload)],
                                 self.max_batch_tokens)
            forwards=0; padded=0
            for group in groups:
                for start in range(0,len(group),16):
                    subset=group[start:start+16]
                    self.fence()
                    batch=[payload[i][0] for i in subset];tokens=[payload[i][1] for i in subset]
                    result=predict_prepared_cpu(self.body,self.head,self.tokenizer,batch,tokens)
                    self.fence()
                    if len(result)!=len(subset):
                        raise ValueError("DECISION_INFERENCE_RESULT_COUNT")
                    for i,value in zip(subset,result):values[i]=value
                    forwards+=1;padded+=len(subset)*max(map(len,tokens))
            return {"probabilities":[list(values[i]) for i in refs],
                    "decisions":len(rows),"unique_decisions":len(payload),
                    "input_tokens":sum(map(len,ids)),"padded_forward_tokens":padded,
                    "forward_calls":forwards,"output_tokens":0}


def load_decision_inference(checkpoint_dir, candidate_dir, *, expected_manifest_sha256,
                            base_manifest_sha256, fence, cpu_threads=3,
                            dtype="bfloat16", max_length=2048,max_batch_tokens=2048):
    """Load exact trained tensors once; no optimizer, checkpointing or generation."""
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM
    from peft import PeftModel
    if dtype not in ("bfloat16","float32"):
        raise ValueError("DECISION_INFERENCE_DTYPE_INVALID")
    fence()
    root=Path(checkpoint_dir);base_path=root.with_name(root.name+".manifest.json")
    if file_digest(base_path)!=base_manifest_sha256:
        raise ValueError("DECISION_BASE_MANIFEST_CHANGED")
    base=json.loads(base_path.read_bytes())
    revision=base["revision"]
    manifest,target=read_candidate(candidate_dir,expected_manifest_sha256=expected_manifest_sha256,
        revision=revision,base_manifest_sha256=base_manifest_sha256)
    verify_checkpoint(root,revision,base["sha256"],model_id=MODEL)
    fence()
    configure_decision_cpu_threads(torch,cpu_threads)
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    check_verbalizers(tok)
    model,info=Qwen3_5ForCausalLM.from_pretrained(root,local_files_only=True,
        trust_remote_code=False,use_safetensors=True,dtype=getattr(torch,dtype),output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys","mismatched_keys","error_msgs")):
        raise ValueError("DECISION_BASE_WEIGHTS_INCOMPLETE")
    head=DecisionHead(model.get_output_embeddings().weight[VERBALIZER_IDS])
    body=model.model;body.config.use_cache=False;del model
    body=PeftModel.from_pretrained(body,target.path,is_trainable=False,autocast_adapter_dtype=True,
                                    local_files_only=True)
    if verify_loaded_adapter(body,target)!=target.artifact_sha256:
        raise ValueError("DECISION_INFERENCE_ADAPTER_MISMATCH")
    load_decision_head(head,candidate_dir,manifest)
    body.requires_grad_(False);head.requires_grad_(False)
    # Existing exact AVX2 BF16 projection implementation, no additional cache RAM.
    enable_frozen_bf16_cpu_projection(body)
    read_candidate(candidate_dir,expected_manifest_sha256=expected_manifest_sha256,
        revision=revision,base_manifest_sha256=base_manifest_sha256)
    fence()
    return DecisionInference(tok,body,head,fence=fence,max_length=max_length,
                             max_batch_tokens=max_batch_tokens)
