"""Owner job preparation: no real data grants or optimizer execution in tests."""
import json,tempfile,unittest,time
from pathlib import Path
from unittest.mock import patch
from runtime import training_job as j
from runtime.model_gate import AdmissionError

class FormalJobTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        (self.root/"training-owner").mkdir(mode=0o700)
        (self.root/"training-owner"/"approvals").mkdir(mode=0o700)
        self.batch={"dataset_version":"v1","dataset_digest":"a"*64,"rights_receipt_sha256":"b"*64,"rows":[{}]}
        self.dev=[["dev","c"*64,[]]]
        self.job={"binding_sha256":"d"*64,"dataset_version":"v1","dataset_digest":"a"*64,
                  "dev_holdout_digest":"c"*64,"checkpoint_manifest_sha256":"e"*64,
                  "memory_reservation_bytes":100,"params":dict(j.INITIAL_SFT_PARAMS),"rights_receipt_sha256":"b"*64}
        self.job["packet_digest"]=j.job_digest(self.job)
    def prepare(self,**changes):
        args=dict(model_key="qwen35",run_id="run1",version="v1",dev_digest="c"*64,reservation=100,
            request_id="request1",expires_at=int(time.time())+100,
            read_prepared=lambda *_:{"batch":self.batch,"dev_rows":self.dev},
            read_bound_batch=lambda _:self.batch,read_dev=lambda *_:self.dev)
        args.update(changes)
        with patch.object(j,"build_job",return_value=self.job):
            return j.prepare(self.root,**args)
    def test_readback_before_existing_job_and_approval(self):
        request=self.prepare()
        self.assertEqual(j.read_job(self.root,request["packet_digest"]),self.job)
        approval=j.read_intent(self.root/"training-owner"/"approvals"/"request1.json")
        self.assertEqual(approval["binding_sha256"],self.job["binding_sha256"])
        self.assertEqual(approval["expected_generation"],0)
    def test_reservation_free_decision_packet_preserves_legacy_identity(self):
        old=dict(self.job)
        self.assertTrue(j.valid_job_fields(old))
        self.assertFalse(j.valid_job_fields({k:v for k,v in old.items() if k!="memory_reservation_bytes"}))
        decision={k:v for k,v in old.items() if k!="memory_reservation_bytes"}
        decision.update(dataset_version="direct-native-decision-fixture",params={"objective":"decision-v1"})
        decision["packet_digest"]=j.job_digest(decision)
        self.assertTrue(j.valid_job_fields(decision))
        folder=self.root/"training-owner"/"jobs";folder.mkdir(mode=0o700)
        j.reserve_intent(folder/(decision["packet_digest"]+".json"),decision)
        self.assertEqual(j.read_job(self.root,decision["packet_digest"]),decision)
        self.assertEqual(j.job_digest(old),old["packet_digest"])

    def test_teacher_only_prepare_rejects_local_and_mixed_before_job_publication(self):
        from runtime.qwen_distillation import TEACHER
        teacher={"teacher_model":TEACHER,"provenance":"teacher_fixture"}
        local={"teacher_model":None,"provenance":"local_independently_verified"}
        for rows in ([local],[teacher,local],[{**teacher,"provenance":"local_independently_verified"}]):
            self.batch["rows"]=rows
            with self.assertRaisesRegex(AdmissionError,"TEACHER_ONLY_REQUIRED"):
                self.prepare(teacher_only=True)
            self.assertFalse((self.root/"training-owner"/"jobs").exists())
            self.assertEqual(list((self.root/"training-owner"/"approvals").iterdir()),[])
        self.batch["rows"]=[teacher]
        self.assertEqual(self.prepare(teacher_only=True)["packet_digest"],self.job["packet_digest"])

    def test_teacher_replay_allows_only_identified_retained_rows(self):
        from runtime.qwen_distillation import TEACHER
        teacher={"source_asset_id":"new","teacher_model":TEACHER,"provenance":"case_teacher_verified"}
        local={"source_asset_id":"old","teacher_model":None,"provenance":"local_independently_verified"}
        self.batch["rows"]=[local,teacher]
        for retained in (["other"],["old","new"],["old","old"],["new"],[]):
            self.batch["retained_replay_asset_ids"]=retained
            with self.assertRaisesRegex(AdmissionError,"TEACHER_ONLY_REQUIRED|REPLAY_BINDING_INVALID"):
                self.prepare(teacher_only=True)
        self.batch["retained_replay_asset_ids"]=["old"]
        self.assertEqual(self.prepare(teacher_only=True)["packet_digest"],self.job["packet_digest"])
        with self.assertRaisesRegex(AdmissionError,"PACKET_OR_RIGHTS_CHANGED"):
            self.prepare(teacher_only=True,read_bound_batch=lambda _:{**self.batch,"retained_replay_asset_ids":[]})

    def test_changed_batch_creates_no_job_or_approval(self):
        with self.assertRaisesRegex(AdmissionError,"PACKET_OR_RIGHTS_CHANGED"):
            self.prepare(read_bound_batch=lambda _:{**self.batch,"dataset_digest":"f"*64})
        self.assertFalse((self.root/"training-owner"/"jobs").exists())
        self.assertEqual(list((self.root/"training-owner"/"approvals").iterdir()),[])
    def test_no_owner_data_does_not_publish(self):
        def denied(*_):raise AdmissionError(403,"TRAINING_KB_OWNER_DENIED")
        with self.assertRaisesRegex(AdmissionError,"OWNER_DENIED"):self.prepare(read_prepared=denied)
        self.assertFalse((self.root/"training-owner"/"jobs").exists())

    def make_prelease_failure(self, *, known=True, automatic_decision=False):
        from runtime.training_owner import digest as owner_digest
        request_id="auto-native-fixture" if automatic_decision else "request1"
        if automatic_decision:
            self.job["params"]={"objective":"decision-v1"}
            self.job["packet_digest"]=j.job_digest(self.job)
        req=self.prepare(request_id=request_id,run_id="decision-fixture" if automatic_decision else "run1")
        approved=j.read_intent(self.root/"training-owner"/"approvals"/(request_id+".json"))
        launch={"schema":"gace.ai-core.owner-launch/v1","approved_digest":owner_digest(approved),
                "request_id":request_id,"state":"RESERVED"}
        spawn={**launch,"state":"SPAWNED","pid":2147483647,"start_ticks":1,
               "argv_sha256":"a"*64,"worker_source_sha256":"b"*64}
        ack={"request_id":request_id,"worker_id":"pid-2147483647-1","evidence_sha256":owner_digest(spawn)}
        dispatch={"schema":"gace.ai-core.training-dispatch/v1",**approved,"state":"ACKNOWLEDGED","worker_receipt":ack}
        for name,value in (("training-dispatch-0.json",dispatch),("training-owner-launch-0.json",launch),
                           ("training-owner-spawn-0.json",spawn)):
            j.reserve_intent(self.root/name,value)
        log=self.root/"training-owner-worker-0.log"
        log.write_text("Traceback: acquire_training_writer\nmodel_gate.AdmissionError: "+
                       ("TRAINING_MEMORY_RESERVATION_DENIED" if known else "UNKNOWN")+"\n")
        log.chmod(0o600)
        (self.root/"model-resource-v1.lock").touch(mode=0o600)
        return req
    def make_failed_retirement(self):
        import hashlib,os
        from runtime.training_writer import write_record
        from runtime.model_gate import model_resource_lock
        self.make_prelease_failure()
        # This separate fixture represents the actual prior worker having
        # entered and failed, not the prelease failure case above.
        log=self.root/"training-owner-worker-0.log"
        log.write_text("fixture terminal failure after writer entry\n")
        st=(self.root/"model-resource-v1.lock").stat()
        journal={"schema":"gace.ai-core.training-writer/v2","epoch":1,"generation":1,
            "writer_id":"writer1","run_id":"run1","model":"qwen35","binding_sha256":self.job["binding_sha256"],
            "gate_instance":"gate1","state":"FAILED","process_id":2147483647,
            "lock_device":st.st_dev,"lock_inode":st.st_ino,"completed_runs":{}}
        write_record(self.root/"training-writer-v1.json",journal)
        raw=(self.root/"training-writer-v1.json").read_bytes()
        args={"expected_generation":1,"expected_writer_sha256":hashlib.sha256(raw).hexdigest()}
        self.addCleanup(patch.stopall)
        patch.object(j,"run_paths",return_value=(self.root/"output",self.root/"output.lock")).start()
        with model_resource_lock(self.root,exclusive=True) as fd:
            binding=j._failed_retirement_snapshot(self.root,1,args["expected_writer_sha256"],fd)
        evidence={"schema":"gace.ai-core.failed-writer-terminal-evidence/v1","binding_digest":j.owner_digest(binding),
            "artifact_state":"ABSENT_VERIFIED",
            "worker_exit":{"status":"ORIGINAL_OWNER_EXIT_VERIFIED","spawn_sha256":binding["spawn_sha256"],
                           "worker_log_sha256":binding["worker_log_sha256"],"exit_receipt_sha256":"1"*64},
            "external_effects":{"status":"RECONCILED_NO_PENDING_EFFECTS","packet_digest":binding["packet_digest"],
                                "rights_receipt_sha256":binding["rights_receipt_sha256"],"reconciliation_sha256":"2"*64}}
        approvals=self.root/"training-owner"/"approvals"
        ep=approvals/"failed-writer-retirement-1.evidence.json"
        ap=approvals/"failed-writer-retirement-1.approval.json"
        j.reserve_intent(ep,evidence)
        approval={"schema":"gace.ai-core.failed-writer-retirement-approval/v1","scope":j.FAILED_RETIREMENT_SCOPE,
            "binding_digest":j.owner_digest(binding),"evidence_sha256":hashlib.sha256(ep.read_bytes()).hexdigest(),
            "decision_sha256":"3"*64,"expires_at":int(time.time())+60}
        j.reserve_intent(ap,approval)
        return args,raw,ep,ap

    def test_failed_retirement_immutable_nontraining_and_readback(self):
        args,raw,ep,ap=self.make_failed_retirement()
        before={p:p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        with patch("runtime.training_owner.ProcessDispatcher.__call__",side_effect=AssertionError("must not dispatch")):
            result=j.retire_failed_writer(self.root,**args)
            self.assertEqual(result["state"],"RETIRED_FAILED_FOR_MAINTENANCE")
            self.assertEqual(j.read_failed_writer_retirement(self.root,**args),result)
            self.assertEqual(j.retire_failed_writer(self.root,**args),result)
        self.assertTrue(all(p.read_bytes()==v for p,v in before.items()))
        self.assertEqual((self.root/"training-writer-v1.json").read_bytes(),raw)
        self.assertEqual(j.read_record(self.root/"training-writer-v1.json")["state"],"FAILED")
        self.assertEqual(j.read_record(self.root/"training-writer-v1.json")["completed_runs"],{})
        self.assertEqual(set(p for p in self.root.rglob("*") if p.is_file())-set(before),
            {ep.with_name("failed-writer-retirement-1.json")})

    def test_failed_retirement_missing_or_changed_approval_fails_closed(self):
        args,raw,ep,ap=self.make_failed_retirement()
        ap.unlink()
        with self.assertRaisesRegex(AdmissionError,"OWNER_PROOF_REQUIRED"):
            j.retire_failed_writer(self.root,**args)
        self.assertFalse(ep.with_name("failed-writer-retirement-1.json").exists())
        self.assertEqual((self.root/"training-writer-v1.json").read_bytes(),raw)

    def test_failed_retirement_unknown_external_effect_refused(self):
        args,raw,ep,ap=self.make_failed_retirement()
        value=j.read_intent(ep);value["external_effects"]["status"]="UNKNOWN"
        ep.unlink();j.reserve_intent(ep,value)
        with self.assertRaisesRegex(AdmissionError,"TERMINAL_EVIDENCE_INVALID"):
            j.retire_failed_writer(self.root,**args)
        self.assertFalse(ep.with_name("failed-writer-retirement-1.json").exists())

    def test_failed_retirement_rejects_pending_or_artifact_or_changed_writer(self):
        args,raw,ep,ap=self.make_failed_retirement()
        current=self.root/"training-dispatch-1.json";j.reserve_intent(current,{"fixture":True})
        with self.assertRaisesRegex(AdmissionError,"PENDING_INTENT"):
            j.retire_failed_writer(self.root,**args)
        current.unlink()
        checkpoint=self.root/"output.optimizer";checkpoint.mkdir()
        with self.assertRaisesRegex(AdmissionError,"ARTIFACT_PRESENT"):
            j.retire_failed_writer(self.root,**args)
        checkpoint.rmdir()
        with self.assertRaisesRegex(AdmissionError,"WRITER_MISMATCH"):
            j.retire_failed_writer(self.root,**{**args,"expected_writer_sha256":"9"*64})
        self.assertFalse(ep.with_name("failed-writer-retirement-1.json").exists())

    def test_failed_retirement_lock_contention_and_tampered_original(self):
        from runtime.model_gate import model_resource_lock
        args,raw,ep,ap=self.make_failed_retirement()
        with model_resource_lock(self.root):
            with self.assertRaisesRegex(AdmissionError,"LEASE_BUSY"):
                j.retire_failed_writer(self.root,**args)
        j.retire_failed_writer(self.root,**args)
        (self.root/"training-owner-worker-0.log").write_text("changed")
        with self.assertRaisesRegex(AdmissionError,"TERMINAL_EVIDENCE_INVALID"):
            j.read_failed_writer_retirement(self.root,**args)

    def test_failed_retirement_expired_new_approval_and_forged_receipt_refused(self):
        args,raw,ep,ap=self.make_failed_retirement()
        approval=j.read_intent(ap);approval["expires_at"]=1
        ap.unlink();j.reserve_intent(ap,approval)
        with self.assertRaisesRegex(AdmissionError,"APPROVAL_EXPIRED"):
            j.retire_failed_writer(self.root,**args)
        # Existing immutable record cannot be passed as an invented success.
        path=ep.with_name("failed-writer-retirement-1.json")
        j.reserve_intent(path,{"schema":j.FAILED_RETIREMENT_SCHEMA,"state":"RETIRED_FAILED_FOR_MAINTENANCE"})
        with self.assertRaisesRegex(AdmissionError,"RECEIPT_INVALID"):
            j.read_failed_writer_retirement(self.root,**args)
        self.assertEqual((self.root/"training-writer-v1.json").read_bytes(),raw)

    def test_failed_retirement_independent_exit_proof_must_bind_original_spawn(self):
        args,raw,ep,ap=self.make_failed_retirement()
        import hashlib
        evidence=j.read_intent(ep);evidence["worker_exit"]["spawn_sha256"]="9"*64
        ep.unlink();j.reserve_intent(ep,evidence)
        approval=j.read_intent(ap);approval["evidence_sha256"]=hashlib.sha256(ep.read_bytes()).hexdigest()
        ap.unlink();j.reserve_intent(ap,approval)
        with self.assertRaisesRegex(AdmissionError,"TERMINAL_EVIDENCE_INVALID"):
            j.retire_failed_writer(self.root,**args)
        self.assertFalse(ep.with_name("failed-writer-retirement-1.json").exists())
        self.assertEqual((self.root/"training-writer-v1.json").read_bytes(),raw)

    def test_known_prelease_failure_retired_once_and_old_approval_denied(self):
        from runtime.training_owner import PrivateApprovalReader
        req=self.make_prelease_failure()
        with patch.object(j,"run_paths",return_value=(self.root/"output",self.root/"output.lock")):
            result=j.retire_failed_prelease(self.root,"request1")
            self.assertEqual(result["state"],"RETIRED_BEFORE_WRITER")
            self.assertEqual(j.retire_failed_prelease(self.root,"request1"),result)
        self.assertFalse((self.root/"training-dispatch-0.json").exists())
        self.assertFalse((self.root/"training-owner-worker-0.log").exists())
        self.assertIsNone(PrivateApprovalReader(self.root/"training-owner"/"approvals")("start","qwen35",req))
        with self.assertRaisesRegex(AdmissionError,"PRELEASE_REQUEST_RETIRED"):
            self.prepare()
        self.assertEqual(self.prepare(request_id="request2")["expected_generation"],0)
    def test_unknown_prelease_failure_does_not_remove_dispatch(self):
        self.make_prelease_failure(known=False)
        with patch.object(j,"run_paths",return_value=(self.root/"output",self.root/"output.lock")):
            with self.assertRaisesRegex(AdmissionError,"PRELEASE_OUTCOME_UNKNOWN"):
                j.retire_failed_prelease(self.root,"request1")
        self.assertTrue((self.root/"training-dispatch-0.json").exists())
        self.assertFalse((self.root/"training-owner"/"approvals"/"request1.prelease-failed.json").exists())
    def test_prelease_artifact_prevents_retirement(self):
        self.make_prelease_failure()
        (self.root/"output.partial").mkdir()
        with patch.object(j,"run_paths",return_value=(self.root/"output",self.root/"output.lock")):
            with self.assertRaisesRegex(AdmissionError,"PRELEASE_ARTIFACT_PRESENT"):
                j.retire_failed_prelease(self.root,"request1")
        self.assertTrue((self.root/"training-dispatch-0.json").exists())

    def test_automatic_decision_recovery_retires_only_proven_failure(self):
        self.make_prelease_failure(automatic_decision=True)
        with patch.object(j,"run_paths",return_value=(self.root/"output",self.root/"output.lock")):
            receipt=j.reconcile_automatic_decision_prelease(self.root)
            self.assertEqual(receipt["state"],"RETIRED_BEFORE_WRITER")
            self.assertIsNone(j.reconcile_automatic_decision_prelease(self.root))
        self.assertFalse((self.root/"training-dispatch-0.json").exists())
        from runtime import training_writer
        gib=1024**3
        blocked={"swap":0,"current":33*gib,"high":34*gib,"owner_current":2*gib,"owner_max":23*gib,"host_available":30*gib}
        ready={**blocked,"current":23*gib}
        with patch.object(training_writer,"resource_snapshot",return_value=blocked):
            self.assertIsNone(j.decision_retry_request(self.root,"auto-native-fixture","decision-fixture",0,100))
        with patch.object(training_writer,"resource_snapshot",return_value=ready):
            retry=j.decision_retry_request(self.root,"auto-native-fixture","decision-fixture",0,100)
            self.assertNotEqual(retry,"auto-native-fixture")
            self.assertEqual(retry,j.decision_retry_request(self.root,"auto-native-fixture","decision-fixture",0,100))

    def test_automatic_resource_recovery_prelease_preserves_checkpoint(self):
        from runtime.training_writer import write_record
        from runtime.qwen_distillation import OptimizerCheckpoint
        import hashlib
        request_id="auto-decision-recovery-fixture"; run="decision-fixture"
        self.job["params"]={"objective":"decision-v1"};self.job["packet_digest"]=j.job_digest(self.job)
        packet=self.job["packet_digest"]
        self.prepare(request_id="unused",run_id=run)
        record={"schema":"gace.ai-core.training-writer/v1","epoch":1,"writer_id":"writer",
                "run_id":run,"model":"qwen35","binding_sha256":self.job["binding_sha256"],
                "gate_instance":"gate","state":"STOPPED"}
        write_record(self.root/"training-writer-v1.json",record)
        approved={"request_id":request_id,"run_id":run,"expected_generation":1,"packet_digest":packet,
                  "action":"recovery","model":"qwen35","binding_sha256":record["binding_sha256"],
                  "expires_at":int(time.time())+100}
        approved["approval_digest"]=j.owner_digest(approved)
        j.reserve_intent(self.root/"training-owner"/"approvals"/(request_id+".json"),approved)
        launch={"schema":"gace.ai-core.owner-launch/v1","approved_digest":j.owner_digest(approved),
                "request_id":request_id,"state":"RESERVED"}
        spawn={**launch,"state":"SPAWNED","pid":2147483647,"start_ticks":1,"argv_sha256":"a"*64,"worker_source_sha256":"b"*64}
        dispatch={"schema":"gace.ai-core.training-dispatch/v1",**approved,"state":"ACKNOWLEDGED",
                  "worker_receipt":{"request_id":request_id,"worker_id":"pid-2147483647-1","evidence_sha256":j.owner_digest(spawn)}}
        for name,value in (("training-dispatch-1.json",dispatch),("training-owner-launch-1.json",launch),("training-owner-spawn-1.json",spawn)):
            j.reserve_intent(self.root/name,value)
        log=self.root/"training-owner-worker-1.log"
        log.write_text("Traceback: acquire_training_writer\nruntime.model_gate.AdmissionError: TRAINING_MEMORY_RESERVATION_DENIED\n")
        log.chmod(0o600);(self.root/"model-resource-v1.lock").touch(mode=0o600)
        out=self.root/"output";cp=out.with_name("output.optimizer");cp.mkdir(mode=0o700)
        content=b"saved step";sha=hashlib.sha256(content).hexdigest()
        ref={"schema":OptimizerCheckpoint.SCHEMA,"epoch":1,"writer_id":"writer","step":1,"binding":"c"*64,
             "state_sha256":sha,"directory":"step-00000001-"+sha}
        state=cp/ref["directory"];state.mkdir(mode=0o700);(state/"state.pt").write_bytes(content);(state/"state.pt").chmod(0o600)
        j.reserve_intent(cp/"latest.json",ref)
        j.reserve_intent(cp/"resource-pause-1.json",{"schema":"gace.decision-resource-pause/v2","generation":1,
             "run_id":run,"writer_id":"writer","binding_sha256":record["binding_sha256"],"packet_digest":packet,"checkpoint":ref})
        with patch.object(j,"run_paths",return_value=(out,self.root/"output.lock")):
            self.assertEqual(j.reconcile_automatic_decision_prelease(self.root)["state"],"RETIRED_BEFORE_WRITER")
        self.assertEqual((state/"state.pt").read_bytes(),content)
        self.assertEqual(j.read_record(self.root/"training-writer-v1.json"),record)
        self.assertFalse((self.root/"training-dispatch-1.json").exists())

    def test_automatic_decision_unknown_preserves_dispatch(self):
        self.make_prelease_failure(known=False,automatic_decision=True)
        with patch.object(j,"run_paths",return_value=(self.root/"output",self.root/"output.lock")):
            self.assertIsNone(j.reconcile_automatic_decision_prelease(self.root))
        self.assertTrue((self.root/"training-dispatch-0.json").exists())

    def test_automatic_decision_does_not_retire_manual_request(self):
        self.make_prelease_failure()
        self.assertIsNone(j.reconcile_automatic_decision_prelease(self.root))
        self.assertTrue((self.root/"training-dispatch-0.json").exists())

if __name__=="__main__":unittest.main()
