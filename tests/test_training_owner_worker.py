"""Fixed worker entrypoint tests: no actual owner grant or model execution."""
import hashlib
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from runtime import training_owner_worker as worker,training_control as tc
from runtime.model_gate import AdmissionError

class FixedWorkerTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix="ai-core-fixed-worker-")
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.authority=self.root/"authority.py"
        self.raw=b"def read_job(x): return x\ndef read_authorized_verified_batch(x): return x\ndef read_dev_holdout(x,y): return (x,y)\n"
        self.authority.write_bytes(self.raw)
        self.authority.chmod(0o600)
        self.hash=hashlib.sha256(self.raw).hexdigest()

    def test_private_source_pin_and_callbacks(self):
        r=worker.configured_authority(self.authority,self.hash)
        self.assertEqual(set(r),set(worker.CALLBACKS))
        self.assertEqual(r["read_dev_holdout"]("a","b"),("a","b"))
        self.authority.write_bytes(self.raw+b"# changed\n")
        with self.assertRaisesRegex(AdmissionError,"HASH_MISMATCH"):
            worker.configured_authority(self.authority,self.hash)

    def test_running_worker_rejects_changed_authority_before_next_read(self):
        readers=worker.configured_authority(self.authority,self.hash)
        self.assertEqual(readers["read_job"]("packet"),"packet")
        self.authority.write_bytes(self.raw+b"# changed")
        for key,args in (("read_job",("packet",)),
                         ("read_authorized_verified_batch",("job",)),
                         ("read_dev_holdout",("version","digest"))):
            with self.assertRaisesRegex(AdmissionError,"HASH_MISMATCH"):
                readers[key](*args)

    def test_authority_changed_during_readback_is_not_accepted(self):
        original=worker.authority_source
        calls=[]
        def change_after_callback(path,expected):
            calls.append(1)
            if len(calls)==3:self.authority.write_bytes(self.raw+b"# changed")
            return original(path,expected)
        with patch.object(worker,"authority_source",side_effect=change_after_callback):
            readers=worker.configured_authority(self.authority,self.hash)
            with self.assertRaisesRegex(AdmissionError,"HASH_MISMATCH"):
                readers["read_job"]("packet")
        self.assertEqual(len(calls),3)

    def test_public_and_symlink_source_refused(self):
        self.authority.chmod(0o644)
        with self.assertRaisesRegex(AdmissionError,"SOURCE_INVALID"):
            worker.configured_authority(self.authority,self.hash)
        self.authority.chmod(0o600)
        link=self.root/"link.py";link.symlink_to(self.authority)
        with self.assertRaisesRegex(AdmissionError,"SOURCE_UNAVAILABLE"):
            worker.configured_authority(link,self.hash)

    def test_no_dispatch_does_not_load_authority(self):
        with patch.object(worker,"configured_authority") as load:
            with self.assertRaisesRegex(AdmissionError,"APPROVED_DISPATCH_REQUIRED"):
                worker.run_generation(self.root,0,self.authority,self.hash)
            load.assert_not_called()

    def test_exact_dispatch_composes_real_entrypoint(self):
        a={"schema":"gace.ai-core.training-dispatch/v1","request_id":"test-start",
           "run_id":"test-run","expected_generation":0,"packet_digest":"a"*64,
           "approval_digest":"b"*64,"action":"start","model":"qwen35",
           "binding_sha256":"c"*64,"expires_at":int(time.time())+30,"state":"RESERVED"}
        tc.reserve_intent(tc.dispatch_path(self.root,0),a)
        with patch.object(worker,"execute_formal_worker",return_value=0) as actual:
            self.assertEqual(worker.run_generation(self.root,0,self.authority,self.hash),0)
            args,kw=actual.call_args
            self.assertEqual(args,(self.root,0))
            self.assertEqual(set(kw),set(worker.CALLBACKS))
            self.assertEqual(kw["read_job"]("packet"),"packet")
        with self.assertRaisesRegex(AdmissionError,"HASH_MISMATCH"):
            worker.run_generation(self.root,0,self.authority,"0"*64)

    def test_missing_callbacks_refused(self):
        raw=b"def read_job(x): return x\n"
        self.authority.write_bytes(raw)
        with self.assertRaisesRegex(AdmissionError,"FORMAL_OWNER_NOT_CONNECTED"):
            worker.configured_authority(self.authority,hashlib.sha256(raw).hexdigest())


    def test_reconcile_rejects_other_model_receipt_before_owner_read(self):
        import json
        from dataclasses import asdict
        from runtime.adapter_receipts import CandidateBinding
        from runtime.qwen_distillation import CODER_MODEL
        binding=CandidateBinding("test-run",CODER_MODEL,"base","dataset","a"*64,"b"*64)
        (self.root/"trained-receipt.json").write_text(json.dumps({"binding":asdict(binding)}))
        with patch("runtime.run_teacher_sft_v1.run_paths",return_value=(self.root,None)), \
             patch.object(worker,"read_completed_batch") as read, \
             patch("runtime.adapter_receipts.read_published_trained") as trained:
            with self.assertRaisesRegex(AdmissionError,"CONSUMPTION_BINDING_REQUIRED"):
                worker.reconcile_completed_batch("test-run","qwen35",self.authority,self.hash)
            read.assert_not_called()
            trained.assert_not_called()


if __name__=="__main__":
    unittest.main()
