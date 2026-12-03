"""The production direct-script worker must use its own Source revision."""
import subprocess
import sys
import unittest
from pathlib import Path
from runtime import run_teacher_sft_v1 as trainer, training_writer, training_control, qwen_distillation

class FormalTrainerSourceIdentityTests(unittest.TestCase):
    def test_package_uses_same_runtime_modules(self):
        self.assertIs(trainer.acquire_training_writer,training_writer.acquire_training_writer)
        self.assertIs(trainer.verify_dispatch,training_control.verify_dispatch)
        self.assertIs(trainer.DistillationError,qwen_distillation.DistillationError)

    def test_direct_worker_import_uses_same_runtime_modules(self):
        root=Path(__file__).resolve().parents[1]/"runtime"
        code=(
            "import run_teacher_sft_v1 as t, training_writer as w, training_control as c, qwen_distillation as q;"
            "assert t.acquire_training_writer is w.acquire_training_writer;"
            "assert t.verify_dispatch is c.verify_dispatch;"
            "assert t.DistillationError is q.DistillationError"
        )
        r=subprocess.run([sys.executable,"-B","-c",code],cwd=root,capture_output=True,text=True,timeout=15)
        self.assertEqual(r.returncode,0,r.stderr)

if __name__=="__main__":
    unittest.main()
