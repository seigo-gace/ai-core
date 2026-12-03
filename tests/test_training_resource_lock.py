import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from test_model_gate import FakeDriver, specs
from runtime.model_gate import AdmissionError, Coordinator, model_resource_lock


class TrainingResourceKernelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.driver = FakeDriver(("granite", "coder"))
        self.coordinator = Coordinator(specs(), self.driver)
        self.coordinator.configure_recovery(self.root)

    def child_exclusive(self):
        script = """
import sys
from runtime.model_gate import AdmissionError, model_resource_lock
try:
    with model_resource_lock(sys.argv[1], exclusive=True):
        print("ACQUIRED")
except AdmissionError as e:
    print(e.code)
    sys.exit(42)
"""
        return subprocess.run([sys.executable, "-B", "-c", script, str(self.root)],
                              text=True, capture_output=True, timeout=15)

    def test_real_kernel_conflict_until_inference_release(self):
        with self.coordinator.lease("granite"):
            child = self.child_exclusive()
            self.assertEqual(child.returncode, 42, child.stderr)
            self.assertEqual(child.stdout.strip(), "MODEL_RESOURCE_LEASE_BUSY")
            self.assertEqual(self.coordinator.active["granite"], 1)
        child = self.child_exclusive()
        self.assertEqual(child.returncode, 0, child.stderr)
        self.assertEqual(child.stdout.strip(), "ACQUIRED")

    def test_exclusive_holder_blocks_all_model_effects(self):
        with model_resource_lock(self.root, exclusive=True):
            for action in (
                lambda: self.coordinator.acquire("granite"),
                lambda: self.coordinator.acquire("ministral"),
                lambda: self.coordinator.handoff_begin("granite", "qwen3", "fixture"),
                lambda: self.coordinator.handoff_finish("fixture"),
                self.coordinator.reap,
                self.coordinator.recover_orphans,
                self.coordinator.preflight,
            ):
                with self.assertRaisesRegex(AdmissionError, "MODEL_RESOURCE_LEASE_BUSY"):
                    action()
            self.assertFalse(self.driver.ops)
            self.assertEqual(sum(self.coordinator.active.values()), 0)
        with self.coordinator.lease("coder"):
            self.assertEqual(self.coordinator.active["coder"], 1)

    def test_failed_inference_acquire_releases_kernel_lock(self):
        with self.assertRaisesRegex(AdmissionError, "UNKNOWN_MODEL"):
            self.coordinator.acquire("invalid")
        child = self.child_exclusive()
        self.assertEqual(child.returncode, 0, child.stderr)

    def test_trainer_cannot_initialize_or_use_missing_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(AdmissionError, "MODEL_RESOURCE_LOCK_UNAVAILABLE"):
                with model_resource_lock(tmp, exclusive=True):
                    self.fail("missing lock accepted")
            with self.assertRaisesRegex(AdmissionError, "INITIALIZATION_DENIED"):
                with model_resource_lock(tmp, exclusive=True, initialize=True):
                    self.fail("trainer initialized lock")
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_symlink_and_broad_permissions_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "other"
            target.touch(mode=0o600)
            lock = root / "model-resource-v1.lock"
            lock.symlink_to(target)
            with self.assertRaisesRegex(AdmissionError, "LOCK_UNAVAILABLE"):
                with model_resource_lock(root, exclusive=True):
                    self.fail("symlink accepted")
            lock.unlink()
            lock.touch(mode=0o644)
            os.chmod(lock, 0o644)
            with self.assertRaisesRegex(AdmissionError, "LOCK_INVALID"):
                with model_resource_lock(root, exclusive=True):
                    self.fail("broad access accepted")

    def test_two_shared_inference_holders_preserved(self):
        with self.coordinator.lease("granite"), self.coordinator.lease("coder"):
            self.assertEqual(sum(self.coordinator.active.values()), 2)
            self.assertEqual(self.child_exclusive().returncode, 42)
        self.assertEqual(self.child_exclusive().returncode, 0)


if __name__ == "__main__":
    unittest.main()
