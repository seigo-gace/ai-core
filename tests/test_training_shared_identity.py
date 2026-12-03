"""CORE-01 shared-state identity checks; no model or provider fixture claims."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from runtime import training_owner as owner, model_gate as gate

class SharedIdentityTests(unittest.TestCase):
    def test_same_uid_private_directory_reuses_existing_lock(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with gate.model_resource_lock(root,initialize=True) as fd:
                before=os.fstat(fd)
                control=owner.connect_training_owner(root,str(os.geteuid()))
                self.assertIsNotNone(control)
                self.assertEqual((before.st_dev,before.st_ino),(root.joinpath("model-resource-v1.lock").stat().st_dev,root.joinpath("model-resource-v1.lock").stat().st_ino))
                with self.assertRaisesRegex(gate.AdmissionError,"MODEL_RESOURCE_LEASE_BUSY"):
                    with gate.model_resource_lock(root,exclusive=True):
                        self.fail("second holder admitted")
    def test_foreign_owner_rejected_before_permission_change(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            root.chmod(0o755)
            with self.assertRaisesRegex(gate.AdmissionError,"TRAINING_SHARED_STATE_UID_MISMATCH"):
                owner.connect_training_owner(root,str(os.geteuid()+1))
            self.assertEqual(root.stat().st_mode&0o777,0o755)
    def test_arbitrary_directory_not_tightened(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            root.chmod(0o755)
            with self.assertRaisesRegex(gate.AdmissionError,"TRAINING_OWNER_DIRECTORY_INVALID"):
                owner.connect_training_owner(root,str(os.geteuid()))
            self.assertEqual(root.stat().st_mode&0o777,0o755)
    def test_foreign_lock_rejected_even_if_process_can_open(self):
        with tempfile.TemporaryDirectory() as d:
            with gate.model_resource_lock(d,initialize=True):
                pass
            uid=os.geteuid()
            with patch.object(gate.os,"geteuid",return_value=uid+1):
                with self.assertRaisesRegex(gate.AdmissionError,"MODEL_RESOURCE_LOCK_INVALID"):
                    with gate.model_resource_lock(d):
                        self.fail("foreign lock accepted")
    def test_unconfigured_inference_preserved(self):
        self.assertIsNone(owner.connect_training_owner("/not-needed",None))

if __name__=="__main__":
    unittest.main()
