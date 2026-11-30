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
    def test_changed_batch_creates_no_job_or_approval(self):
        with self.assertRaisesRegex(AdmissionError,"PACKET_OR_RIGHTS_CHANGED"):
            self.prepare(read_bound_batch=lambda _:{**self.batch,"dataset_digest":"f"*64})
        self.assertFalse((self.root/"training-owner"/"jobs").exists())
        self.assertEqual(list((self.root/"training-owner"/"approvals").iterdir()),[])
    def test_no_owner_data_does_not_publish(self):
        def denied(*_):raise AdmissionError(403,"TRAINING_KB_OWNER_DENIED")
        with self.assertRaisesRegex(AdmissionError,"OWNER_DENIED"):self.prepare(read_prepared=denied)
        self.assertFalse((self.root/"training-owner"/"jobs").exists())

if __name__=="__main__":unittest.main()
