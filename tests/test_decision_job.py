import json
import unittest
from unittest.mock import Mock, patch
from runtime.decision_job import FIXED, dev_projection, validate_params, partition, dev_score, build_params
from runtime.qwen_distillation import digest

def typed():
    return {"kind":"noul","state":"原文","question":"Verified?","options":["false","true"]}

class DecisionJobTests(unittest.TestCase):
    def test_independent_gold_preserves_system(self):
        messages=[{"role":"system","content":"Independent oracle context"},
                  {"role":"user","content":json.dumps(typed())},
                  {"role":"assistant","content":json.dumps({"answer":True})}]
        projected=dev_projection([["case",digest(messages),messages]])
        self.assertEqual(projected[0]["gold_index"],1)
        self.assertEqual(projected[0]["row"]["state"],{"system":messages[0]["content"],"state":"原文"})
        messages[-1]["content"]=json.dumps({"target":[.2,.8]})
        self.assertEqual(dev_projection([["case",digest(messages),messages]]),[])
    def test_decision_params_are_distinct_from_sft(self):
        p={**FIXED,"projection_digest":"a"*64,"dev_projection_digest":"b"*64,
           "max_length":2048,"max_batch_tokens":2048}
        validate_params(p)
        self.assertEqual(FIXED["dtype"],"bfloat16")
        # Previously pinned jobs must remain readable without rebinding.
        validate_params({**p,"dtype":"float32"})
        self.assertEqual(FIXED["cpu_threads"],3)
        validate_params({**p,"cpu_threads":6})
        with self.assertRaises(ValueError):validate_params({**p,"dtype":"float16"})
        for bad in ({**p,"objective":"sft"},{**p,"max_batch_tokens":8192},{**p,"cpu_threads":12}):
            with self.assertRaises(ValueError):validate_params(bad)
    def test_predecessor_identity_is_bound_to_decision_params(self):
        p={**FIXED,"projection_digest":"a"*64,"dev_projection_digest":"b"*64,
           "max_length":2048,"max_batch_tokens":2048,
           "previous_decision":{"run_id":"decision-first","manifest_sha256":"c"*64}}
        validate_params(p)
        with self.assertRaisesRegex(ValueError,"PREDECESSOR_INVALID"):
            validate_params({**p,"previous_decision":{"run_id":"direct-native-sft","manifest_sha256":"c"*64}})

    def test_build_params_uses_actual_token_lengths_and_previous_candidate(self):
        from unittest.mock import Mock
        rows=[{"row":{**typed(),"target":[0,1]},"target_provenance":"original_full_distribution"}]
        previous={"run_id":"decision-first","manifest_sha256":"c"*64}
        tok=Mock()
        tok.return_value.input_ids=[[7]*2100]
        with patch("runtime.decision_job.project_rows",return_value=(rows,[])), patch("transformers.AutoTokenizer.from_pretrained",return_value=tok):
            p=build_params("pinned",[],[],[],previous=previous)
            self.assertEqual(p["max_length"],2304)
            self.assertEqual(p["max_batch_tokens"],2304)
            self.assertEqual(p["batch_policy"],"token-budget")
            self.assertEqual(p["save_state_every"],100)
            self.assertEqual(p["previous_decision"],previous)
            self.assertEqual(p["projection_digest"],digest(rows))
            self.assertEqual(p["dev_projection_digest"],digest([]))
            tok.assert_called_once()
            self.assertFalse(tok.call_args.kwargs["truncation"])
            old=build_params("pinned",[],[],[],previous=previous,recipe={})
            self.assertEqual(old,{k:v for k,v in p.items() if k not in ("batch_policy","save_state_every")})
            tok.return_value.input_ids=[[7]*8193]
            with self.assertRaisesRegex(ValueError,"FULL_CONTEXT_REQUIRED"):
                build_params("pinned",[],[],[],previous=previous)

    def test_partition_keeps_order_and_budget(self):
        rows=[{"row":{**typed(),"state":str(i),"target":[0,1]}} for i in range(20)]
        with patch("runtime.decision_distillation.prepare_batch",side_effect=lambda tok,rows,**k:(rows,[[1]*1100 for _ in rows])):
            result=partition(None,rows,{"max_length":2048,"max_batch_tokens":2048})
        self.assertEqual([r["state"] for batch in result for r in batch],[str(i) for i in range(20)])
        self.assertTrue(all(len(b)==1 for b in result))

    def test_native_token_sizing_batches_without_changing_order(self):
        items=[{"row":{**typed(),"state":str(i),"target":[0,1]}} for i in range(257)]
        def encoded(tok,rows,**kwargs):
            self.assertEqual(kwargs["max_batch_tokens"],2048*len(rows))
            return rows,[[1]*(1000+int(r["state"])%2) for r in rows]
        with patch("runtime.decision_distillation.prepare_batch",side_effect=encoded) as prepare:
            batches=partition(None,items,{"max_length":2048,"max_batch_tokens":2048})
            self.assertEqual(prepare.call_count,3)
        self.assertEqual([r["state"] for b in batches for r in b],[str(i) for i in range(257)])
        self.assertTrue(all(len(b)<=2 for b in batches))

    def test_dev_score_batches_and_keeps_gold_out_of_inference(self):
        dev=[{"row":{**typed(),"state":str(i),"target":[0,1]},"gold_index":1}
             for i in range(5)]
        params={"max_length":2048,"max_batch_tokens":2048}
        calls=[]
        def predict(body,head,tok,rows,ids):
            self.assertEqual(len(ids),len(rows))
            self.assertTrue(all(set(row)=={"kind","state","question","options"} for row in rows))
            calls.append([row["state"] for row in rows])
            return [[.25,.75] for row in rows]
        with patch("runtime.decision_distillation.prepare_batch",side_effect=lambda tok,rows,**k:(rows,[[1]*1000 for _ in rows])) as prepare, patch("runtime.decision_job.predict_prepared_cpu",side_effect=predict):
            result=dev_score(None,None,None,dev,params,lambda:None)
            self.assertEqual(prepare.call_count,1)
        self.assertEqual(calls,[["0","1"],["2","3"],["4"]])
        self.assertEqual(result["cases"],5)
        self.assertEqual(result["gold_accuracy"],1.)
        with patch("runtime.decision_distillation.prepare_batch",side_effect=lambda tok,rows,**k:(rows,[[1]*1000 for _ in rows])), patch("runtime.decision_job.predict_prepared_cpu",return_value=[]):
            with self.assertRaisesRegex(ValueError,"PREDICTION_COUNT"):
                dev_score(None,None,None,dev,params,lambda:None)

    def test_resource_pause_requires_current_committed_checkpoint(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import Mock
        from runtime.decision_job import decision_step_boundary
        from runtime.training_writer import GIB
        from runtime.training_control import read_intent
        from runtime.model_gate import AdmissionError
        writer=Mock(spec=__import__("runtime.training_writer",fromlist=["TrainingWriter"]).TrainingWriter);writer.reservation=14*GIB
        writer.record={"epoch":3,"writer_id":"writer","run_id":"decision-unit","binding_sha256":"a"*64}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            snap={"current":33*GIB,"high":34*GIB}
            with patch("runtime.decision_job.resource_snapshot",return_value=snap):
                with self.assertRaisesRegex(AdmissionError,"HEADROOM_UNQUALIFIED"):
                    decision_step_boundary(writer,root,"b"*64,None,0,4)
                with self.assertRaisesRegex(AdmissionError,"HEADROOM_UNQUALIFIED"):
                    decision_step_boundary(writer,root,"b"*64,{"epoch":2,"writer_id":"old","step":1},1,4)
                self.assertFalse(list(root.iterdir()))
                ref={"epoch":3,"writer_id":"writer","step":2}
                with self.assertRaisesRegex(AdmissionError,"RESOURCE_PAUSE"):
                    decision_step_boundary(writer,root,"b"*64,ref,2,4)
                marker=read_intent(root/"resource-pause-3.json")
                self.assertEqual(marker["checkpoint"],ref)
                self.assertEqual(marker["generation"],3)
                self.assertEqual(marker["packet_digest"],"b"*64)
            with patch("runtime.decision_job.resource_snapshot",return_value={"current":30*GIB,"high":34*GIB}):
                self.assertIsNone(decision_step_boundary(writer,root,"b"*64,None,0,4))

    def test_interval_checkpoint_only_on_actual_pause(self):
        import tempfile
        from pathlib import Path
        from runtime.decision_job import decision_step_boundary
        from runtime.training_writer import GIB
        from runtime.model_gate import AdmissionError
        writer=Mock(spec=__import__("runtime.training_writer",fromlist=["TrainingWriter"]).TrainingWriter)
        writer.record={"epoch":3,"writer_id":"writer","run_id":"decision-unit","binding_sha256":"a"*64}
        ref={"epoch":3,"writer_id":"writer","step":2}
        save=Mock(return_value=ref)
        with tempfile.TemporaryDirectory() as d,patch("runtime.decision_job.resource_snapshot",return_value={"current":20*GIB,"high":34*GIB}) as snapshot:
            root=Path(d)
            decision_step_boundary(writer,root,"b"*64,None,2,5,checkpoint_now=save)
            save.assert_not_called()
            snapshot.return_value={"current":33*GIB,"high":34*GIB}
            with self.assertRaisesRegex(AdmissionError,"RESOURCE_PAUSE"):
                decision_step_boundary(writer,root,"b"*64,None,2,5,checkpoint_now=save)
            save.assert_called_once_with()

    def test_inference_yield_uses_same_model_queue_only_and_committed_step(self):
        import tempfile
        from pathlib import Path
        from runtime.decision_job import decision_step_boundary,qwen_inference_demand
        from runtime.training_writer import GIB
        from runtime.training_control import read_intent
        from runtime.model_gate import AdmissionError
        writer=Mock(spec=__import__("runtime.training_writer",fromlist=["TrainingWriter"]).TrainingWriter)
        writer.record={"epoch":3,"writer_id":"writer","run_id":"decision-unit","binding_sha256":"a"*64}
        ref={"epoch":3,"writer_id":"writer","step":1}
        status={"queued_by_model":{"coder":1,"qwen35":0},"active":{"coder":1,"qwen35":0},"queued":1}
        with tempfile.TemporaryDirectory() as d,patch("runtime.decision_job.resource_snapshot",return_value={"current":20*GIB,"high":34*GIB}):
            root=Path(d);read=lambda:status
            self.assertIsNone(decision_step_boundary(writer,root,"b"*64,ref,1,2,gate_status=read))
            status["queued_by_model"]["qwen35"]=1;status["queued"]=2
            self.assertIsNone(decision_step_boundary(writer,root,"b"*64,None,0,2,gate_status=read))
            self.assertIsNone(decision_step_boundary(writer,root,"b"*64,ref,2,2,gate_status=read))
            self.assertFalse(list(root.iterdir()))
            with self.assertRaisesRegex(AdmissionError,"RESOURCE_PAUSE"):
                decision_step_boundary(writer,root,"b"*64,ref,1,2,gate_status=read)
            marker=read_intent(root/"resource-pause-3.json")
            self.assertEqual(marker["scope"],"inference")
            self.assertEqual(marker["queued"],1)
            self.assertEqual(marker["checkpoint"],ref)
            self.assertNotIn("margin_bytes",marker)
            with self.assertRaisesRegex(AdmissionError,"QUEUE_UNVERIFIED"):
                qwen_inference_demand({**status,"queued":1})

    def test_repeat_pause_retains_earlier_immutable_checkpoint(self):
        import tempfile,time
        from pathlib import Path
        from runtime.decision_job import decision_step_boundary,pause_checkpoint_lineage
        from runtime.training_control import reserve_intent,read_intent,dispatch_path
        from runtime.training_writer import GIB
        from runtime.model_gate import AdmissionError
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);cp=folder/"cp";cp.mkdir(mode=0o700)
            approvals=folder/"training-owner"/"approvals";approvals.mkdir(parents=True,mode=0o700)
            writer=Mock(spec=__import__('runtime.training_writer',fromlist=['TrainingWriter']).TrainingWriter);writer.folder=folder
            writer.record={"epoch":3,"writer_id":"old","run_id":"decision-repeat","binding_sha256":"a"*64}
            ref={"epoch":3,"writer_id":"old","step":1}
            packet="b"*64
            reserve_intent(cp/"latest.json",ref)
            with patch("runtime.decision_job.resource_snapshot",return_value={"current":33*GIB,"high":34*GIB}):
                with self.assertRaisesRegex(AdmissionError,"RESOURCE_PAUSE"):
                    decision_step_boundary(writer,cp,packet,ref,1,2)
                approval={"request_id":"recovery","run_id":"decision-repeat","expected_generation":3,
                          "packet_digest":packet,"action":"recovery","model":"qwen35",
                          "binding_sha256":"a"*64,"expires_at":int(time.time())+600}
                approval["approval_digest"]=digest(approval)
                reserve_intent(approvals/"recovery.json",approval)
                reserve_intent(dispatch_path(folder,3),{**approval,"schema":"gace.ai-core.training-dispatch/v1",
                    "state":"ACKNOWLEDGED","worker_receipt":{"request_id":"recovery","worker_id":"worker","evidence_sha256":"d"*64}})
                writer.record={**writer.record,"epoch":4,"writer_id":"new"}
                self.assertFalse(pause_checkpoint_lineage(folder,cp,"c"*64,writer.record,ref))
                self.assertTrue(pause_checkpoint_lineage(folder,cp,packet,writer.record,ref))
                with self.assertRaisesRegex(AdmissionError,"RESOURCE_PAUSE"):
                    decision_step_boundary(writer,cp,packet,ref,1,2)
                self.assertEqual(read_intent(cp/"resource-pause-4.json")["checkpoint"],ref)
                self.assertEqual(read_intent(cp/"latest.json"),ref)

    def test_live_microbatch_shrinks_only_physical_work(self):
        from runtime.decision_job import decision_microbatch_tokens
        from runtime.training_writer import GIB
        writer=Mock(spec=__import__('runtime.training_writer',fromlist=['TrainingWriter']).TrainingWriter);writer.record={"epoch":1,"writer_id":"writer"}
        s={"current":24*GIB,"high":34*GIB,"owner_current":12*GIB,
           "owner_max":23*GIB,"host_available":30*GIB}
        with patch("runtime.decision_job.resource_snapshot",return_value=s) as resource:
            self.assertEqual(decision_microbatch_tokens(writer,1024),1024)
            resource.return_value={**s,"current":29*GIB}
            self.assertEqual(decision_microbatch_tokens(writer,1024),512)
            resource.return_value={**s,"current":31*GIB}
            self.assertEqual(decision_microbatch_tokens(writer,1024),256)
            resource.return_value={**s,"owner_current":22*GIB}
            self.assertEqual(decision_microbatch_tokens(writer,1024),1)

    def test_qwen_owner_limit_pauses_even_when_parent_has_room(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import Mock
        from runtime.decision_job import decision_step_boundary
        from runtime.training_writer import GIB
        from runtime.training_control import read_intent
        from runtime.model_gate import AdmissionError
        writer=Mock(spec=__import__("runtime.training_writer",fromlist=["TrainingWriter"]).TrainingWriter);writer.reservation=14*GIB
        writer.record={"epoch":3,"writer_id":"writer","run_id":"decision-unit","binding_sha256":"a"*64}
        ref={"epoch":3,"writer_id":"writer","step":2}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with patch("runtime.decision_job.resource_snapshot",return_value={"current":20*GIB,"high":34*GIB,"owner_current":10*GIB,"owner_max":23*GIB}):
                self.assertIsNone(decision_step_boundary(writer,root,"b"*64,ref,2,4))
            # Exceeding the historical 14 GiB reservation is not pressure.
            with patch("runtime.decision_job.resource_snapshot",return_value={"current":24*GIB,"high":34*GIB,"owner_current":16*GIB,"owner_max":23*GIB}):
                self.assertIsNone(decision_step_boundary(writer,root,"b"*64,ref,2,4))
            with patch("runtime.decision_job.resource_snapshot",return_value={"current":28*GIB,"high":34*GIB,"owner_current":22*GIB,"owner_max":23*GIB}):
                with self.assertRaisesRegex(AdmissionError,"RESOURCE_PAUSE"):
                    decision_step_boundary(writer,root,"b"*64,ref,2,4)
                marker=read_intent(root/"resource-pause-3.json")
                self.assertEqual(marker["scope"],"owner")
                self.assertEqual(marker["high_bytes"],23*GIB)
                self.assertEqual(marker["checkpoint"],ref)

    def test_recovery_reuses_same_packet_and_denies_tamper_manual_stop(self):
        import tempfile,hashlib,time
        from pathlib import Path
        from unittest.mock import Mock
        from runtime.decision_job import prepare_resource_recovery, decision_step_boundary
        from runtime.training_writer import GIB
        from runtime.training_control import reserve_intent,read_intent,dispatch_path
        from runtime.qwen_distillation import OptimizerCheckpoint
        from runtime.model_gate import AdmissionError
        now=int(time.time())
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            approvals=folder/"training-owner"/"approvals";approvals.mkdir(parents=True,mode=0o700)
            output=folder/"decision-unit";checkpoint=folder/"decision-unit.optimizer";checkpoint.mkdir(mode=0o700)
            record={"state":"STOPPED","epoch":3,"writer_id":"writer","run_id":"decision-unit","binding_sha256":"a"*64,"model":"qwen35"}
            writer=Mock(spec=__import__("runtime.training_writer",fromlist=["TrainingWriter"]).TrainingWriter);writer.reservation=14*GIB;writer.record=record
            before={"state":"STOPPED","kernel_lock":"SHARED_AVAILABLE","dispatch":None,"record":record}
            packet="b"*64
            raw=b"checkpoint fixture bytes";state_hash=hashlib.sha256(raw).hexdigest()
            ref={"schema":OptimizerCheckpoint.SCHEMA,"binding":"c"*64,"writer_id":"writer","epoch":3,"step":2,
                 "directory":"step-00000002-"+state_hash,"state_sha256":state_hash}
            state_dir=checkpoint/ref["directory"];state_dir.mkdir(mode=0o700)
            state_file=state_dir/"state.pt";state_file.write_bytes(raw);state_file.chmod(0o600)
            reserve_intent(checkpoint/"latest.json",ref)
            with patch("runtime.decision_job.resource_snapshot",return_value={"current":33*GIB,"high":34*GIB}):
                with self.assertRaisesRegex(AdmissionError,"RESOURCE_PAUSE"):
                    decision_step_boundary(writer,checkpoint,packet,ref,2,4)
            prior={"request_id":"prior","run_id":record["run_id"],"expected_generation":2,"packet_digest":packet,
                   "action":"start","model":"qwen35","binding_sha256":"a"*64,"expires_at":now+600}
            prior["approval_digest"]=digest(prior)
            reserve_intent(approvals/"prior.json",prior)
            reserve_intent(dispatch_path(folder,2),{**prior,"schema":"gace.ai-core.training-dispatch/v1","state":"ACKNOWLEDGED",
                "worker_receipt":{"request_id":"prior","worker_id":"worker1","evidence_sha256":"d"*64}})
            messages=[{"role":"system","content":"independent context"},{"role":"user","content":json.dumps(typed())},
                      {"role":"assistant","content":json.dumps({"answer":True})}]
            dev=[["case",digest(messages),messages]]
            job={"params":{**FIXED,"projection_digest":"e"*64,"dev_projection_digest":digest(dev_projection(dev)),"max_length":2048,"max_batch_tokens":2048},
                 "dataset_version":"direct-native-decision-unit","dev_holdout_digest":digest(dev),
                 "binding_sha256":"a"*64,"memory_reservation_bytes":14*GIB}
            readers={"read_job":Mock(return_value=job),"read_authorized_verified_batch":Mock(),"read_dev_holdout":Mock(return_value=dev)}
            with patch("runtime.training_writer.read_record",return_value=record),patch("runtime.training_control.writer_status",return_value=before),patch("runtime.training_control.stop_requested",return_value=False) as stop,patch("runtime.decision_job.run_paths",return_value=(output,None)),patch("runtime.training_job.read_job",return_value=job),patch("runtime.decision_job.read_bound_decisions",return_value={"projection_digest":"e"*64,"decisions":[{}]}),patch("runtime.decision_job.resource_snapshot",return_value={"current":23*GIB,"high":34*GIB,"owner_current":2*GIB,"owner_max":23*GIB,"swap":0,"host_available":30*GIB}) as resources:
                result=prepare_resource_recovery(folder,before,readers,clock=lambda:now)
                self.assertEqual(result["state"],"DECISION_RECOVERY_READY")
                req=result["request"];self.assertEqual(req["packet_digest"],packet);self.assertEqual(req["expected_generation"],3)
                self.assertEqual(prepare_resource_recovery(folder,before,readers,clock=lambda:now),result)
                resources.return_value={**resources.return_value,"current":33*GIB}
                self.assertEqual(prepare_resource_recovery(folder,before,readers,clock=lambda:now),{"state":"WAIT"})
                # Same job/checkpoint identity, distinct verified inference pause.
                marker_path=checkpoint/"resource-pause-3.json"
                marker=read_intent(marker_path)
                marker_path.unlink()
                reserve_intent(marker_path,{**{k:v for k,v in marker.items() if k not in ("current_bytes","high_bytes","margin_bytes")},"schema":"gace.decision-resource-pause/v3","scope":"inference","queued":1})
                resources.return_value={**resources.return_value,"current":23*GIB}
                with patch("runtime.decision_job.recovery_inference_demand",return_value=(1,0)) as demand:
                    self.assertEqual(prepare_resource_recovery(folder,before,readers,clock=lambda:now),{"state":"WAIT"})
                    demand.return_value=(0,1)
                    self.assertEqual(prepare_resource_recovery(folder,before,readers,clock=lambda:now),{"state":"WAIT"})
                    demand.return_value=(0,0)
                    self.assertEqual(prepare_resource_recovery(folder,before,readers,clock=lambda:now),result)
                stop.return_value=True
                self.assertEqual(prepare_resource_recovery(folder,before,readers,clock=lambda:now),{"state":"WAIT"})
                stop.return_value=False;state_file.write_bytes(b"changed")
                with self.assertRaisesRegex(AdmissionError,"CHECKPOINT_INVALID"):
                    prepare_resource_recovery(folder,before,readers,clock=lambda:now)

    def test_native_generation_pause_recovers_same_packet_with_live_load_capacity(self):
        import tempfile,hashlib,time
        from pathlib import Path
        from unittest.mock import Mock
        from runtime.decision_job import prepare_resource_recovery,decision_step_boundary
        from runtime.training_writer import GIB,TrainingWriter
        from runtime.training_control import reserve_intent,dispatch_path
        from runtime.qwen_distillation import OptimizerCheckpoint
        from runtime.model_gate import AdmissionError
        from runtime.run_teacher_sft_v1 import INITIAL_SFT_PARAMS
        now=int(time.time())
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            approvals=folder/"training-owner"/"approvals";approvals.mkdir(parents=True,mode=0o700)
            run="direct-native-generation-fixture";output=folder/run
            checkpoint=folder/(run+".optimizer");checkpoint.mkdir(mode=0o700)
            record={"state":"STOPPED","epoch":3,"writer_id":"writer","run_id":run,
                    "binding_sha256":"a"*64,"model":"qwen35"}
            writer=Mock(spec=TrainingWriter);writer.reservation=None;writer.record=record
            before={"state":"STOPPED","kernel_lock":"SHARED_AVAILABLE","dispatch":None,"record":record}
            packet="b"*64;raw=b"checkpoint fixture bytes";state_hash=hashlib.sha256(raw).hexdigest()
            ref={"schema":OptimizerCheckpoint.SCHEMA,"binding":"c"*64,"writer_id":"writer","epoch":3,
                 "step":2,"directory":"step-00000002-"+state_hash,"state_sha256":state_hash}
            state_dir=checkpoint/ref["directory"];state_dir.mkdir(mode=0o700)
            state_file=state_dir/"state.pt";state_file.write_bytes(raw);state_file.chmod(0o600)
            reserve_intent(checkpoint/"latest.json",ref)
            with patch("runtime.decision_job.resource_snapshot",return_value={"current":33*GIB,"high":34*GIB}):
                with self.assertRaisesRegex(AdmissionError,"RESOURCE_PAUSE"):
                    decision_step_boundary(writer,checkpoint,packet,ref,2,4)
            prior={"request_id":"prior","run_id":run,"expected_generation":2,"packet_digest":packet,
                   "action":"start","model":"qwen35","binding_sha256":"a"*64,"expires_at":now+600}
            prior["approval_digest"]=digest(prior)
            reserve_intent(approvals/"prior.json",prior)
            reserve_intent(dispatch_path(folder,2),{**prior,"schema":"gace.ai-core.training-dispatch/v1","state":"ACKNOWLEDGED",
                "worker_receipt":{"request_id":"prior","worker_id":"worker1","evidence_sha256":"d"*64}})
            job={"params":{**INITIAL_SFT_PARAMS,"cpu_threads":3},"dataset_version":run,
                 "dataset_digest":"e"*64,"dev_holdout_digest":"f"*64,
                 "rights_receipt_sha256":"1"*64,"binding_sha256":"a"*64}
            batch={k:job[k] for k in ("dataset_version","dataset_digest","rights_receipt_sha256")}
            batch["rows"]=[{"teacher_model":"fixture"}]
            dev=[["fixture","2"*64,[]]]
            readers={"read_job":Mock(return_value=job),"read_authorized_verified_batch":Mock(return_value=batch),
                     "read_dev_holdout":Mock(return_value=dev)}
            with patch("runtime.training_writer.read_record",return_value=record),patch("runtime.training_control.writer_status",return_value=before),patch("runtime.training_control.stop_requested",return_value=False),patch("runtime.decision_job.run_paths",return_value=(output,None)),patch("runtime.training_job.read_job",return_value=job),patch("runtime.training_job.require_teacher_derived_rows") as teacher,patch("runtime.qwen_distillation.read_verified_batch",return_value=[("case","hash",[])]) as normalize,patch("runtime.run_teacher_sft_v1.check_input_binding") as check,patch("runtime.decision_job.decision_model_load_bytes",return_value=10*GIB),patch("runtime.decision_job.resource_snapshot",return_value={"current":20*GIB,"high":34*GIB,"owner_current":2*GIB,"owner_max":23*GIB,"swap":0,"host_available":30*GIB}) as resources:
                result=prepare_resource_recovery(folder,before,readers,clock=lambda:now)
                self.assertEqual(result["state"],"DECISION_RECOVERY_READY")
                self.assertTrue(result["request"]["request_id"].startswith("auto-native-recovery-"))
                self.assertEqual(result["request"]["run_id"],run)
                self.assertEqual(result["request"]["packet_digest"],packet)
                teacher.assert_called_once()
                normalize.assert_called_once()
                check.assert_called_once_with([("case","hash",[])],dev,"e"*64,"f"*64)
                resources.return_value={**resources.return_value,"current":25*GIB}
                self.assertEqual(prepare_resource_recovery(folder,before,readers,clock=lambda:now),{"state":"WAIT"})
                readers["read_authorized_verified_batch"].return_value={**batch,"rights_receipt_sha256":"0"*64}
                with self.assertRaisesRegex(AdmissionError,"PACKET_OR_RIGHTS_CHANGED"):
                    prepare_resource_recovery(folder,before,readers,clock=lambda:now)

    def test_public_original_can_train_before_dev_without_claiming_evaluation(self):
        from runtime.decision_job import check_decision_dev
        rows=[{"target_provenance":"original_full_distribution"}]
        self.assertEqual(check_decision_dev(rows,[],deferred=True),[])
        for invalid,flag in ((rows,False),([{}],True),([],True)):
            with self.assertRaisesRegex(ValueError,"TRAIN_OR_DEV_LABELS_UNAVAILABLE"):
                check_decision_dev(invalid,[],deferred=flag)
        # Empty projected labels from a nonempty DEV must still fail.
        messages=[{"role":"system","content":"context"},{"role":"user","content":json.dumps(typed())},{"role":"assistant","content":json.dumps({"target":[.2,.8]})}]
        with self.assertRaisesRegex(ValueError,"TRAIN_OR_DEV_LABELS_UNAVAILABLE"):
            check_decision_dev(rows,[["case",digest(messages),messages]],deferred=True)

    def test_projection_cache_only_with_actual_owner_and_parent_headroom(self):
        from unittest.mock import Mock
        from runtime.decision_job import projection_cache_budget
        from runtime.training_writer import GIB
        from runtime.training_writer import TrainingWriter
        writer=Mock(spec=TrainingWriter);writer.reservation=14*GIB;writer.record={"writer_id":"writer","epoch":1}
        snap={"current":20*GIB,"high":34*GIB,"owner_current":9*GIB,
              "owner_max":23*GIB,"swap":0,"host_available":30*GIB}
        for changes,expected in (({},256*1024**2),({"owner_current":19*GIB},0),
                                 ({"current":31*GIB},0),({"owner_max":None},0),
                                 ({"swap":1},0),({"host_available":7*GIB},0)):
            with patch("runtime.decision_job.resource_snapshot",return_value={**snap,**changes}):
                self.assertEqual(projection_cache_budget(writer),expected)
        self.assertEqual(writer.assert_current.call_count,6)

if __name__=="__main__":
    unittest.main()
