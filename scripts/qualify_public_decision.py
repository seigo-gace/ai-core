"""Bounded public decision smoke in the already admitted existing owner.

Run only in that owner's container. The installed resource guard and Gate
identity remain authoritative. No model service restart, writer acquisition,
training, deployment, or candidate adoption.
"""
from pathlib import Path
import gc
import json
import os
import sys
import time

# Installed owner modules precede the isolated, exact-source decision modules.
import runtime
from runtime.model_gate import model_resource_lock
from runtime.training_writer import TrainingWriter, resource_snapshot, read_record, GIB
from runtime.training_owner import preflight_formal_owner
from runtime.qwen_distillation import file_digest

stage=Path(sys.argv[1])
if not stage.is_dir() or stage.is_symlink():
    raise ValueError("PUBLIC_QUALIFICATION_STAGE_INVALID")
runtime.__path__.append(str(stage/"runtime"))
from runtime.decision_public import load_public_comparison
from runtime.decision_distillation import predict_cpu

folder=Path("/run/ai-core")
key=os.environ["AI_CORE_API_KEY"]
reservation=14*GIB
base=Path("/home/admin1/projects/ai-core/models/Qwen3.5-4B-hf-851bf6e8")
manifest=json.loads(base.with_name(base.name+".manifest.json").read_bytes())
public=stage/"public"
meta_path=public/"public-candidate-manifest.json"
meta=json.loads(meta_path.read_bytes())
with model_resource_lock(folder,exclusive=True) as fd:
    guard=TrainingWriter(folder,fd,"qwen35",key,reservation)
    live=guard.check_gate(admission=True,allow_idle_residents=True)
    residents=tuple(sorted(live["resident"]))
    record=read_record(folder/"training-writer-v1.json")
    if record is not None and record["state"]!="RELEASED":
        raise ValueError("PUBLIC_QUALIFICATION_WRITER_NOT_IDLE")
    initial=resource_snapshot()
    if (initial["current"]+reservation>initial["high"] or initial["swap"]!=0
            or initial["host_available"]<reservation+4*GIB):
        raise ValueError("PUBLIC_QUALIFICATION_RESOURCE_ADMISSION_DENIED")
    def fence():
        if read_record(folder/"training-writer-v1.json")!=record:
            raise ValueError("PUBLIC_QUALIFICATION_WRITER_CHANGED")
        obs=guard.check_gate(allow_idle_residents=True)
        now=resource_snapshot()
        if (obs["instance"]!=live["instance"] or tuple(sorted(obs["resident"]))!=residents
                or now["current"]>now["high"] or now["swap"]!=0
                or now["oom"]!=initial["oom"] or now["oom_kill"]!=initial["oom_kill"]):
            raise ValueError("PUBLIC_QUALIFICATION_RESOURCE_CHANGED")
        return True
    t=time.perf_counter()
    tok,body,head,temps,identity=load_public_comparison(
        public,expected_manifest_sha256=file_digest(meta_path),expected_revision=meta["revision"],
        checkpoint_dir=base,checkpoint_revision=manifest["revision"],checkpoint_sha256=manifest["sha256"],
        fence=fence,dtype="bfloat16")
    load_ms=(time.perf_counter()-t)*1000
    print(json.dumps({"status":"REAL_4B_PUBLIC_WEIGHTS_LOADED","identity":identity,"load_ms":load_ms}),flush=True)
    rows=[{"kind":"noul","state":"Tests passed; deployment not run.",
           "question":"Has production deployment been verified?","options":["false","true"]},
          {"kind":"choice","state":"Two independent code files have no shared writer.",
           "question":"Can separate work proceed concurrently?","options":["yes","no"]},
          {"kind":"score","state":"A severe regression prevents required behavior.",
           "question":"Rate severity from 0 to 5.","options":list("012345")}]
    measurements=[]
    for batch in ([rows[0]],):
        fence()
        start=time.perf_counter()
        out=predict_cpu(body,head,tok,batch,temperatures=temps)
        elapsed=(time.perf_counter()-start)*1000
        fence()
        assert len(out)==len(batch)
        measurements.append({"decisions":len(batch),"elapsed_ms":elapsed,
                             "probabilities":out})
    del body,head,tok
    gc.collect()
    fence()
    print(json.dumps({"status":"REAL_4B_PUBLIC_COMPARISON_SMOKE_PASS","identity":identity,
                      "load_ms":load_ms,"measurements":measurements,
                      "dtype":"bfloat16","reservation_bytes":reservation,"scope":"SMOKE_NOT_QUALITY_ACCEPTANCE"}),flush=True)
