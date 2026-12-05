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
