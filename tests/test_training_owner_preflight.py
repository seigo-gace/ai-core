"""Actual formal owner startup contract; temporary fixtures, no real training."""
import hashlib,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from runtime import model_gate,training_owner,training_writer,run_teacher_sft_v1

class FormalOwnerPreflightTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.base=self.root/"base";self.base.mkdir()
        (self.base/"config.json").write_text("{}")
        (self.base/"model.safetensors").write_bytes(b"fixture")
        (self.root/"base.manifest.json").write_text("{}")
        self.runs=self.root/"runs";self.runs.mkdir()
        with model_gate.model_resource_lock(self.root,initialize=True):pass
        st=(self.root/"model-resource-v1.lock").stat()
        self.live={"owner_configured":True,"schema":1,
            "source_sha256":hashlib.sha256(Path(model_gate.__file__).read_bytes()).hexdigest(),
            "lock_device":st.st_dev,"lock_inode":st.st_ino}
    def check(self,uid=None):
        with patch.object(run_teacher_sft_v1,"BASE",self.base),patch.object(run_teacher_sft_v1,"RUNS",self.runs), \
             patch.object(training_writer,"resource_snapshot",return_value={}), \
             patch.object(training_writer,"live_status",return_value=self.live), \
             patch.object(training_owner.subprocess,"run") as child:
            training_owner.preflight_formal_owner(self.root,os.geteuid() if uid is None else uid)
            self.assertEqual(child.call_count,1)
    def test_same_inode_and_source_uses_existing_environment(self):
        self.check()
    def test_foreign_uid_rejected(self):
        with self.assertRaisesRegex(model_gate.AdmissionError,"STATE_UID_MISMATCH"):
            self.check(os.geteuid()+1)
    def test_other_inode_and_disabled_owner_rejected(self):
        self.live["lock_inode"]+=1
        with self.assertRaisesRegex(model_gate.AdmissionError,"GATE_IDENTITY_MISMATCH"):self.check()
        self.live["lock_inode"]-=1;self.live["owner_configured"]=False
        with self.assertRaisesRegex(model_gate.AdmissionError,"GATE_IDENTITY_MISMATCH"):self.check()
    def test_missing_model_rejected_before_worker(self):
        (self.base/"model.safetensors").unlink()
        with self.assertRaisesRegex(model_gate.AdmissionError,"MODEL_CHECKPOINT_UNAVAILABLE"):self.check()
