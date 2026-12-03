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


    def test_coder_assets_are_selected_independently(self):
        coder=self.root/"coder";coder.mkdir()
        with patch.object(run_teacher_sft_v1,"BASE",self.base),patch.object(run_teacher_sft_v1,"CODER_BASE",coder):
            training_owner.preflight_model_assets("qwen35")
            with self.assertRaisesRegex(model_gate.AdmissionError,"MODEL_CHECKPOINT_UNAVAILABLE"):
                training_owner.preflight_model_assets("coder")
            (coder/"config.json").write_text("{}")
            (coder/"model.safetensors").write_bytes(b"fixture")
            (self.root/"coder.manifest.json").write_text("{}")
            training_owner.preflight_model_assets("coder")

    def test_model_readback_is_before_dispatch_and_never_blocks_stop(self):
        import time
        from runtime.training_control import reserve_intent
        approvals=self.root/"approvals";approvals.mkdir(mode=0o700)
        checked=[]
        def check_model(model):
            checked.append(model)
            raise model_gate.AdmissionError(503,"TRAINING_MODEL_CHECKPOINT_UNAVAILABLE")
        reader=training_owner.PrivateApprovalReader(approvals,check_model=check_model)
        req={"request_id":"start-coder","run_id":"run1","expected_generation":0,
             "packet_digest":"a"*64,"approval_digest":"b"*64}
        reserve_intent(approvals/"start-coder.json",{**req,"action":"start","model":"coder",
            "binding_sha256":"c"*64,"expires_at":int(time.time())+60})
        with self.assertRaisesRegex(model_gate.AdmissionError,"MODEL_CHECKPOINT_UNAVAILABLE"):
            reader("start","coder",req)
        self.assertEqual(checked,["coder"])
        self.assertEqual(list(self.root.glob("training-dispatch-*")),[])
        stop={**req,"request_id":"stop-coder","expected_generation":1,"writer_id":"writer1"}
        reserve_intent(approvals/"stop-coder.json",{**stop,"action":"stop","model":"coder",
            "binding_sha256":"c"*64,"expires_at":int(time.time())+60})
        self.assertEqual(reader("stop","coder",stop)["writer_id"],"writer1")
        self.assertEqual(checked,["coder"])

    def test_formal_owner_bootstraps_without_issuing_authority_or_dispatch(self):
        import time
        from runtime.training_control import reserve_intent
        script=self.root/"training_owner_worker.py"
        script.write_text("# fixture worker")
        authority=self.root/"training-owner"/"authority.py"
        approvals=authority.parent/"approvals"
        argv=["--state-dir",str(self.root),"--approvals-dir",str(approvals),
              "--gate-uid",str(os.geteuid()),"--worker-script",str(script),
              "--worker-sha256",hashlib.sha256(script.read_bytes()).hexdigest(),
              "--authority-module",str(authority),"--authority-sha256",""]
        with patch.object(training_owner,"preflight_formal_owner"), \
             patch.object(training_owner,"owner_server") as serve:
            self.assertEqual(training_owner.main(argv),0)
            serve.return_value.serve_forever.assert_called_once()
            _,_,reader,dispatcher=serve.call_args.args
            self.assertTrue(approvals.is_dir())
            self.assertFalse(authority.exists())
            self.assertEqual(list(approvals.iterdir()),[])
            req={"request_id":"start1","run_id":"run1","expected_generation":0,
                 "packet_digest":"a"*64,"approval_digest":"b"*64}
            reserve_intent(approvals/"start1.json",{**req,"action":"start","model":"qwen35",
                "binding_sha256":"c"*64,"expires_at":int(time.time())+60})
            with self.assertRaisesRegex(model_gate.AdmissionError,"AUTHORITY_CONFIG_REQUIRED"):
                reader("start","qwen35",req)
            stop={**req,"request_id":"stop1","expected_generation":1,"writer_id":"writer1"}
            reserve_intent(approvals/"stop1.json",{**stop,"action":"stop","model":"qwen35",
                "binding_sha256":"c"*64,"expires_at":int(time.time())+60})
            self.assertEqual(reader("stop","qwen35",stop)["writer_id"],"writer1")
            self.assertEqual(dispatcher.children,{})
