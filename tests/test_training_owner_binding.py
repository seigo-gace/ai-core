"""Formal owner boundary binding. Fixture receipts only, no live admission."""
import copy
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from runtime import training_owner as owner, training_control as tc
from runtime.model_gate import AdmissionError
from runtime.run_teacher_sft_v1 import INITIAL_SFT_PARAMS

class FormalBatchBindingTests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory(prefix="ai-core-bound-owner-")
        self.addCleanup(t.cleanup)
        self.folder=Path(t.name)
        self.job={"packet_digest":"a"*64,"binding_sha256":"c"*64,
            "dataset_version":"initial-test","dataset_digest":"d"*64,
            "dev_holdout_digest":"e"*64,"checkpoint_manifest_sha256":"f"*64,
            "memory_reservation_bytes":1048576,"params":dict(INITIAL_SFT_PARAMS),
            "rights_receipt_sha256":"1"*64}
        tc.reserve_intent(tc.dispatch_path(self.folder,0),{
            "schema":"gace.ai-core.training-dispatch/v1","request_id":"initial-test",
            "run_id":"initial-test","expected_generation":0,"packet_digest":"a"*64,
            "approval_digest":"b"*64,"action":"start","model":"qwen35",
            "binding_sha256":"c"*64,"expires_at":int(time.time())+90,"state":"RESERVED"})
        self.batch={k:self.job[k] for k in ("dataset_version","dataset_digest","rights_receipt_sha256")}
        self.batch["rows"]=[{"fixture":"owner-test-only"}]
        self.seen=[]
        self.read_order=[]
    def read_job(self,d):
        self.assertEqual(d,"a"*64)
        return copy.deepcopy(self.job)
    def read_batch(self,job):
        self.seen.append(copy.deepcopy(job))
        self.read_order.append("batch")
        return copy.deepcopy(self.batch)
    def read_dev(self,version,expected_digest):
        self.assertEqual(version,self.job["dataset_version"])
        self.assertEqual(expected_digest,self.job["dev_holdout_digest"])
        self.assertEqual(self.read_order,["batch"])
        self.read_order.append("dev")
        return [("fixture",)]
    def execute(self,callback):
        with patch("runtime.run_teacher_sft_v1.main",side_effect=callback):
            return owner.execute_formal_worker(self.folder,0,read_job=self.read_job,
                read_authorized_verified_batch=self.read_batch,read_dev_holdout=self.read_dev)
    def test_current_packet_bound_twice(self):
        def trainer(**kw):
            read=kw["read_authorized_verified_batch"]
            self.assertEqual(read("initial-test"),self.batch["rows"])
            self.assertEqual(read("initial-test"),self.batch["rows"])
            return 0
        self.assertEqual(self.execute(trainer),0)
        self.assertEqual(self.seen,[self.job,self.job])
        self.assertEqual(self.read_order,["batch","dev","batch"])
    def test_changed_rights_denied_on_second_read(self):
        def trainer(**kw):
            read=kw["read_authorized_verified_batch"]
            read("initial-test")
            self.job["rights_receipt_sha256"]="2"*64
            with self.assertRaisesRegex(AdmissionError,"PACKET_OR_RIGHTS_CHANGED"):
                read("initial-test")
            return 0
        self.assertEqual(self.execute(trainer),0)
        self.assertEqual(len(self.seen),1)
    def test_wrong_grant_digest_denied(self):
        self.batch["rights_receipt_sha256"]="2"*64
        with self.assertRaisesRegex(AdmissionError,"BATCH_RIGHTS_BINDING_MISMATCH"):
            self.execute(lambda **kw: self.fail("trainer must not start"))
        self.assertEqual(self.read_order,["batch"])
    def test_bare_list_not_authority(self):
        self.batch=[{"fixture":"unbound"}]
        with self.assertRaisesRegex(AdmissionError,"BATCH_RIGHTS_BINDING_MISMATCH"):
            self.execute(lambda **kw: self.fail("trainer must not start"))
        self.assertEqual(self.read_order,["batch"])
    def test_wrong_version_denied_before_reader(self):
        def trainer(**kw):
            with self.assertRaisesRegex(AdmissionError,"DATASET_VERSION_CHANGED"):
                kw["read_authorized_verified_batch"]("other")
        self.execute(trainer)
        self.assertEqual(self.read_order,["batch","dev"])
    def test_revoked_during_read_denied(self):
        def mutate(job):
            self.job["rights_receipt_sha256"]="3"*64
            return copy.deepcopy(self.batch)
        self.read_batch=mutate
        with self.assertRaisesRegex(AdmissionError,"PACKET_OR_RIGHTS_CHANGED"):
            self.execute(lambda **kw: self.fail("trainer must not start"))

if __name__=="__main__":
    unittest.main()
