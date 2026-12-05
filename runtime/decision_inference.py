"""Reuse train-jev's scoring primitives for a resident decision candidate.

No separate scheduler, download, training, adoption or public listener. The
existing AI Core resource owner must retain its lease while this object lives.
"""
from __future__ import annotations

import json
import threading
import time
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
        self.adapter_merged=False
        self.quantized_mlp_projections=0

    def merge_adapter_for_inference(self):
        """Upstream train-jev's in-memory LoRA merge, only on this private copy.

        This is a comparison variant: BF16 rounding can change probabilities,
        so no production selection follows from the merge itself.
        """
        with self.lock:
            self.fence()
            if self.adapter_merged:
                return
            self.body=self.body.merge_and_unload(safe_merge=True)
            self.body.requires_grad_(False);self.body.eval()
            enable_frozen_bf16_cpu_projection(self.body)
            self.adapter_merged=True
            self.fence()

    def quantize_mlp_for_inference(self):
        """Opt-in private comparison; use the measured CPU dynamic INT8 kernel.

        Only merged, frozen Qwen MLP linear projections. Attention, recurrent
        layers, embeddings and learned decision head retain their exact dtype.
        """
        import torch
        with self.lock:
            self.fence()
            if not self.adapter_merged:
                raise ValueError("DECISION_INT8_REQUIRES_MERGED_ADAPTER")
            if self.quantized_mlp_projections:
                return self.quantized_mlp_projections
            engine=torch.backends.quantized.engine
            if engine not in ("x86","fbgemm"):
                raise ValueError("DECISION_INT8_ENGINE_UNQUALIFIED")
            modules=[]
            for name,parent in self.body.named_modules():
                if name.split(".")[-1]!="mlp":
                    continue
                for key in ("gate_proj","up_proj","down_proj"):
                    layer=getattr(parent,key,None)
                    if (type(layer) is not torch.nn.Linear or layer.weight.device.type!="cpu"
                            or layer.weight.dtype!=torch.bfloat16 or layer.weight.requires_grad
                            or (layer.bias is not None and layer.bias.requires_grad)):
                        raise ValueError("DECISION_INT8_MLP_PROJECTION_UNQUALIFIED")
                    modules.append((parent,key))
            if not modules:
                raise ValueError("DECISION_INT8_MLP_PROJECTION_UNQUALIFIED")
            class DynamicProjection(torch.nn.Module):
                def __init__(self,source):
                    super().__init__()
                    # Pack one layer at a time, not a second FP32 model.
                    fp=torch.nn.Linear(source.in_features,source.out_features,bias=source.bias is not None,
                                       dtype=torch.float32,device="cpu")
                    with torch.no_grad():
                        fp.weight.copy_(source.weight.float())
                        if source.bias is not None:fp.bias.copy_(source.bias.float())
                    fp.eval();fp.qconfig=torch.ao.quantization.default_dynamic_qconfig
                    self.packed=torch.ao.nn.quantized.dynamic.Linear.from_float(fp)
                def forward(self,value):
                    return self.packed(value.float()).to(value.dtype)
            for parent,key in modules:
                self.fence()
                setattr(parent,key,DynamicProjection(getattr(parent,key)))
            self.quantized_mlp_projections=len(modules)
            self.body.eval()
            self.fence()
            return self.quantized_mlp_projections

    def predict(self, rows):
        if not isinstance(rows,list) or not 1<=len(rows)<=256:
            raise ValueError("DECISION_INFERENCE_ROW_LIMIT")
        return self.predict_many(rows)

    def predict_many(self, rows):
        """Pack one whole admitted System One request by length and exact token identity.

        Tokenize in the existing 256-row chunks and bound the accumulated
        window by actual input tokens. Only execution grouping changes; no
        prompt truncation, model duplication or cross-request result cache.
        """
        if not isinstance(rows,list) or not 1<=len(rows)<=1536:
            raise ValueError("DECISION_INFERENCE_ROW_LIMIT")
        with self.lock:
            self.fence()
            values=[None]*len(rows)
            window={};payload=[];window_tokens=0
            input_tokens=0;unique_decisions=0;forwards=0;padded=0
            window_limit=256*self.max_length

            def flush():
                nonlocal window_tokens,unique_decisions,forwards,padded
                groups=micro_batches([(len(seq),i) for i,(_,seq,_) in enumerate(payload)],
                                     self.max_batch_tokens)
                for group in groups:
                    for start in range(0,len(group),16):
                        subset=group[start:start+16]
                        self.fence()
                        batch=[payload[i][0] for i in subset];tokens=[payload[i][1] for i in subset]
                        result=predict_prepared_cpu(self.body,self.head,self.tokenizer,batch,tokens)
                        self.fence()
                        if len(result)!=len(subset):
                            raise ValueError("DECISION_INFERENCE_RESULT_COUNT")
                        for i,value in zip(subset,result):
                            for ref in payload[i][2]:values[ref]=list(value)
                        forwards+=1;padded+=len(subset)*max(map(len,tokens))
                unique_decisions+=len(payload)
                window.clear();payload.clear();window_tokens=0

            for start in range(0,len(rows),256):
                self.fence()
                chunk=rows[start:start+256]
                normalized,ids=prepare_batch(self.tokenizer,chunk,max_length=self.max_length,
                    max_batch_tokens=self.max_length*len(chunk),training=False)
                for offset,(row,seq) in enumerate(zip(normalized,ids),start):
                    size=len(seq);input_tokens+=size
                    key=(row["kind"],len(row["options"]),tuple(seq))
                    if key in window:
                        payload[window[key]][2].append(offset)
                        continue
                    if window_tokens+size>window_limit:
                        flush()
                    window[key]=len(payload);payload.append((row,seq,[offset]))
                    window_tokens+=size
            flush()
            if any(value is None for value in values):
                raise ValueError("DECISION_INFERENCE_RESULT_COUNT")
            return {"probabilities":values,
                    "decisions":len(rows),"unique_decisions":unique_decisions,
                    "input_tokens":input_tokens,"padded_forward_tokens":padded,
                    "forward_calls":forwards,"output_tokens":0}



# Text-only System One mapping derived from train-jev serve.py, Apache-2.0,
# shibing624/train-jev@88bcc9d21eb4f3ec07da8183bb3f5898abe36bc5.
# Keep the trained A-P and 0-5 scope: do not invent untrained wide logits.
def _render(value):
    if value is None or value=="":return ""
    return value if isinstance(value,str) else json.dumps(value,ensure_ascii=False)


def systemone_rows(request):
    if (not isinstance(request,dict) or set(request)-{"state","questions"}
            or not isinstance(request.get("state"),(str,dict,list))
            or not isinstance(request.get("questions"),dict)
            or not 1<=len(request["questions"])<=256):
        raise ValueError("DECISION_SYSTEMONE_REQUEST_INVALID")
    state=request["state"]
    if isinstance(state,list) and any(isinstance(x,dict) and
            ("image" in x or x.get("type")=="image_url") for x in state):
        raise ValueError("DECISION_SYSTEMONE_IMAGES_UNSUPPORTED")
    rows=[];meta=[]
    for qid,q in request["questions"].items():
        if (not isinstance(qid,str) or not qid or not isinstance(q,dict)
                or set(q)-{"type","instructions","criteria"}):
            raise ValueError("DECISION_SYSTEMONE_QUESTION_INVALID")
        kind=q.get("type");question=_render(q.get("instructions"));criteria=q.get("criteria")
        if kind=="noul":
            if criteria is not None and not isinstance(criteria,dict):
                raise ValueError("DECISION_SYSTEMONE_CRITERIA_INVALID")
            extra="; ".join(f"{k}: {_render(v)}" for k,v in (criteria or {}).items() if _render(v))
            question+=f" ({extra})" if extra else ""
            options=keys=["false","true"]
        elif kind=="choice":
            if not isinstance(criteria,dict) or not 2<=len(criteria)<=16:
                raise ValueError("DECISION_SYSTEMONE_CRITERIA_INVALID")
            keys=list(criteria)
            options=[k if not _render(v) or _render(v)==k else f"{k}: {_render(v)}"
                     for k,v in criteria.items()]
        elif kind=="score":
            if not isinstance(criteria,list) or not 2<=len(criteria)<=6:
                raise ValueError("DECISION_SYSTEMONE_CRITERIA_INVALID")
            levels=[_render(v) for v in criteria];keys=[str(i) for i in range(len(levels))]
            if len(levels)==6:
                question+=" (levels: "+"; ".join(f"{i} = {v}" for i,v in enumerate(levels))+")"
                options=keys
            else:
                kind="choice";options=levels
        else:
            raise ValueError("DECISION_SYSTEMONE_QUESTION_INVALID")
        from .decision_distillation import validate_row
        row=validate_row({"kind":kind,"state":state,"question":question,"options":options},training=False)
        rows.append(row);meta.append((qid,q,keys))
    return rows,meta


def predict_systemone(lane, requests):
    """Batch independent states through the existing resident owner, in order."""
    if not isinstance(requests,list) or not 1<=len(requests)<=256:
        raise ValueError("DECISION_SYSTEMONE_BATCH_INVALID")
    started=time.perf_counter()
    prepared=[systemone_rows(r) for r in requests]
    rows=[r for batch,_ in prepared for r in batch]
    if len(rows)>1536:
        raise ValueError("DECISION_SYSTEMONE_BATCH_INVALID")
    # The existing owner retains a bounded token window while grouping the
    # full request; avoid independent forward batches at arbitrary row 256.
    result=lane.predict_many(rows)
    predictions=result["probabilities"]
    usage={k:result[k] for k in ("decisions","unique_decisions","input_tokens",
                                        "padded_forward_tokens","forward_calls","output_tokens")}
    if len(predictions)!=len(rows):raise ValueError("DECISION_INFERENCE_RESULT_COUNT")
    answers=[];offset=0
    for _,meta in prepared:
        out={}
        for qid,q,keys in meta:
            p=predictions[offset];offset+=1
            if len(p)!=len(keys):raise ValueError("DECISION_INFERENCE_RESULT_COUNT")
            pr=dict(zip(keys,p));kind=q["type"]
            if kind=="noul":out[qid]={"type":kind,"noul":p[1]}
            elif kind=="choice":
                choice=max(pr,key=pr.__getitem__)
                out[qid]={"type":kind,"choice":choice,"confidence":pr[choice],"probabilities":pr}
            else:
                out[qid]={"type":kind,"score":sum(i*v for i,v in enumerate(p)),
                          "confidence":max(p),"legend":dict(zip(keys,q["criteria"])),"probabilities":pr}
        answers.append(out)
    return {"answers":answers,"usage":usage,"latency_ms":1000*(time.perf_counter()-started)}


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

def qualification_capacity(guard, live, reservation):
    """Admit private inference without duplicating the target's live backend.

    Reuse the training owner's clean model-file cache release only for
    the drained Qwen target. Never lower the reservation or touch Coder's
    files. The caller holds the existing model/writer lease.
    """
    from .model_gate import AdmissionError
    from .training_writer import resource_snapshot, release_inactive_model_cache, GIB
    if "qwen35" in live["resident"]:
        raise AdmissionError(429,"DECISION_QUALIFICATION_TARGET_RESIDENT")
    initial=resource_snapshot()
    if initial["swap"]==0 and initial["current"]+reservation>initial["high"]:
        before=initial
        guard.check_gate(admission=True)
        release_inactive_model_cache(model="qwen35")
        for attempt in range(5):
            initial=resource_snapshot()
            if (initial["oom"]!=before["oom"] or initial["oom_kill"]!=before["oom_kill"]
                    or initial["swap"]!=0):
                raise AdmissionError(503,"DECISION_QUALIFICATION_RESOURCE_CHANGED")
            if initial["current"]+reservation<=initial["high"]:break
            if attempt<4:time.sleep(1)
        guard.check_gate(admission=True)
    if (initial["current"]+reservation>initial["high"] or initial["host_available"]<reservation+4*GIB
            or initial["swap"]!=0 or type(initial.get("owner_current")) is not int
            or type(initial.get("owner_max")) is not int
            or initial["owner_current"]+reservation>initial["owner_max"]):
        raise AdmissionError(429,"DECISION_QUALIFICATION_HEADROOM_UNAVAILABLE")
    return initial


def qualify_candidate_batch(folder, api_key, run_id, expected_manifest_sha256, request):
    """Use the existing private owner and resource lease for a candidate-only
    request. Load once per batch; release the private model before returning.
    This is not the production resident/selection path.
    """
    import gc
    from .model_gate import training_execution_lock, AdmissionError
    from .training_writer import TrainingWriter, resource_snapshot, read_record, GIB
    from .training_control import writer_status
    from .training_job import read_job
    from .decision_job import reconcile_completed
    from .run_teacher_sft_v1 import BASE, run_paths
    if (not isinstance(request,dict) or set(request) not in ({"requests","merge_adapter"},{"requests","merge_adapter","quantize_mlp"})
            or type(request["merge_adapter"]) is not bool or type(request.get("quantize_mlp",False)) is not bool
            or request.get("quantize_mlp",False) and not request["merge_adapter"]):
        raise ValueError("DECISION_QUALIFICATION_REQUEST_INVALID")
    if not isinstance(request["requests"],list) or not 1<=len(request["requests"])<=256:
        raise ValueError("DECISION_SYSTEMONE_BATCH_INVALID")
    # Validate every request before paying for a model load.
    parsed=[systemone_rows(x) for x in request["requests"]]
    if sum(len(rows) for rows,_ in parsed)>1536:
        raise ValueError("DECISION_SYSTEMONE_BATCH_INVALID")
    folder=Path(folder);root,_=run_paths(run_id,model_key="qwen35")
    reservation=14*GIB
    with training_execution_lock(folder,"qwen35") as (fd,scoped):
        w=writer_status(folder)
        if w["state"]!="RELEASED" or w["dispatch"] is not None:
            raise AdmissionError(429,"DECISION_QUALIFICATION_WRITER_BUSY")
        receipt=reconcile_completed(root,run_id,read_job=lambda digest:read_job(folder,digest),folder=folder)
        if receipt["manifest_sha256"]!=expected_manifest_sha256:
            raise ValueError("DECISION_QUALIFICATION_CANDIDATE_CHANGED")
        guard=TrainingWriter(folder,fd,"qwen35",api_key,reservation,scoped_fd=scoped)
        live=guard.check_gate(admission=True,allow_idle_residents=True)
        record=read_record(folder/"training-writer-v1.json")
        initial=qualification_capacity(guard,live,reservation)
        def fence():
            # The existing Gate verifies the other model's independent
            # resource ceiling. Its legitimate state changes are not a
            # reason to abort this candidate, unlike target residency.
            observed=guard.check_gate()
            now=resource_snapshot()
            if (read_record(folder/"training-writer-v1.json")!=record
                    or observed["instance"]!=live["instance"] or "qwen35" in observed["resident"]
                    or now["current"]>now["high"] or now["swap"]!=0 or now["oom"]!=initial["oom"]
                    or now["oom_kill"]!=initial["oom_kill"]
                    or type(now.get("owner_current")) is not int
                    or now["owner_current"]>min(now.get("owner_max") or 0,initial["owner_current"]+reservation)):
                raise AdmissionError(503,"DECISION_QUALIFICATION_RESOURCE_CHANGED")
            if observed.get("queued_by_model",{}).get("qwen35",0):
                raise AdmissionError(429,"DECISION_QUALIFICATION_YIELD_TO_QWEN")
            return True
        lane=None
        try:
            started=time.perf_counter()
            lane=load_decision_inference(BASE,root,expected_manifest_sha256=expected_manifest_sha256,
                     base_manifest_sha256=file_digest(BASE.with_name(BASE.name+".manifest.json")),fence=fence)
            load_ms=1000*(time.perf_counter()-started)
            if request["merge_adapter"]:
                started=time.perf_counter();lane.merge_adapter_for_inference()
                merge_ms=1000*(time.perf_counter()-started)
            else:
                merge_ms=0.0
            quantize_ms=0.0
            if request.get("quantize_mlp",False):
                started=time.perf_counter();lane.quantize_mlp_for_inference()
                quantize_ms=1000*(time.perf_counter()-started)
            result=predict_systemone(lane,request["requests"])
            fence()
            return {**result,"candidate_manifest_sha256":expected_manifest_sha256,"model":MODEL,
                    "scope":"CANDIDATE_QUALIFICATION_NOT_ADOPTED","load_ms":load_ms,
                    "merge_ms":merge_ms,"adapter_merged":request["merge_adapter"],
                    "quantize_ms":quantize_ms,"quantized_mlp_projections":lane.quantized_mlp_projections}
        finally:
            del lane
            gc.collect()
