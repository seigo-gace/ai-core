import json
import unittest
import tempfile
from pathlib import Path
from unittest.mock import Mock

from runtime.model_gate import AdmissionError, ExistingContainerDriver, Coordinator, load_policy, model_specs_from_compose, verify_parent_budget

ROOT = Path(__file__).resolve().parents[1]

class PublicDistilledPolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = load_policy(ROOT / "runtime/model-policy.distilled.yaml")
        self.specs = model_specs_from_compose(ROOT / "compose.runtime.distilled.yml", self.policy)

    def test_pinned_weights_and_private_independent_routes(self):
        weights = json.loads((ROOT / "runtime/distilled-weights.json").read_text())["models"]
        self.assertEqual(set(weights), set(self.specs))
        self.assertEqual(set(self.specs), {"deepseek4b", "qwen38", "mimo9b", "dasd4b"})
        self.assertEqual({m for m, s in self.specs.items() if s["warm"]}, {"deepseek4b", "qwen38", "mimo9b"})
        self.assertEqual(self.policy["max_resident"], 4)
        self.assertEqual(self.policy["max_active"], 2)
        self.assertEqual(len({s["gate_port"] for s in self.specs.values()}), 4)
        for name, spec in self.specs.items():
            self.assertEqual(spec["model_id"], "/models/" + weights[name]["file"])
            self.assertRegex(weights[name]["sha256"], r"^[a-f0-9]{64}$")
            self.assertEqual(spec["backend_socket"], "/run/ai-core-backend/" + name + ".sock")
            self.assertEqual(spec["cpu_limit"], 3)
            self.assertEqual(spec["memory_limit_bytes"], (9 if name == "mimo9b" else 6) * 1024**3)

    def test_legacy_and_writer_must_be_stopped_before_replacement(self):
        driver = ExistingContainerDriver(ROOT / "compose.runtime.distilled.yml")
        for name, code in (("ai-qwen35", "RETIRED_BACKEND_STILL_RUNNING"),
                           ("ai-coder", "RETIRED_BACKEND_STILL_RUNNING"),
                           ("ai-core-training-owner", "TRAINING_OWNER_STILL_RUNNING")):
            driver._run = Mock(return_value=name)
            with self.assertRaises(AdmissionError) as cm:
                driver.assert_retired_backends_stopped(self.specs)
            self.assertEqual(cm.exception.code, code)
        driver._run = Mock(return_value="ai-deepseek4b\nai-mimo9b")
        driver.assert_retired_backends_stopped(self.specs)

    def test_existing_policy_unchanged(self):
        old = load_policy(ROOT / "runtime/model-policy.yaml")
        self.assertEqual(set(old["models"]), {"coder", "qwen35"})

    def test_three_warm_plus_cold_specialist_fit_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "ai"
            folder.mkdir()
            (folder / "memory.max").write_text(str(36 * 1024**3))
            (folder / "memory.high").write_text(str(34 * 1024**3))
            (folder / "cpu.max").write_text("600000 100000")
            budget = verify_parent_budget(self.specs, self.policy, cgroup_root=Path(tmp), control_group="/ai")
            self.assertEqual(budget["selected_cpu_ceiling"], 6)
            self.assertEqual(budget["selected_memory_ceiling"], 27 * 1024**3)

    def test_specialist_does_not_evict_three_warm_models(self):
        from test_model_gate import FakeDriver
        warm = {"deepseek4b", "qwen38", "mimo9b"}
        now = [100.0]
        driver = FakeDriver(tuple(warm))
        controller = Coordinator(self.specs, driver, max_loaded=4, max_active=2,
                                 restore_warm=True, idle_seconds=120, clock=lambda: now[0])
        controller.preflight()
        with controller.lease("dasd4b"):
            self.assertEqual(driver.loaded, warm | {"dasd4b"})
        now[0] += 121
        controller.reap()
        self.assertEqual(driver.loaded, warm)

    def test_distilled_models_report_exact_physical_identity_under_lease(self):
        from test_model_gate import FakeDriver
        driver = FakeDriver(tuple(self.specs))
        controller = Coordinator(self.specs, driver, max_loaded=4, max_active=2)
        for name in self.specs:
            identity = {}
            with controller.lease(name, inference_identity=identity):
                self.assertEqual(identity, {
                    "schema": "gace.ai-core.inference-weight/v1",
                    "gate_model": name,
                    "model_id": self.specs[name]["model_id"],
                    "status": "NOT_VERIFIED",
                })

    def test_distilled_leases_on_existing_scoped_training_volume(self):
        from test_model_gate import FakeDriver
        from runtime.model_gate import TRAINING_LOCK_SCOPES, model_resource_lock, training_execution_lock
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with model_resource_lock(folder, initialize=True):
                pass
            for scope in TRAINING_LOCK_SCOPES:
                with model_resource_lock(folder, initialize=True, scope=scope):
                    pass
            controller = Coordinator(self.specs, FakeDriver(tuple(self.specs)), max_loaded=4, max_active=2)
            controller.configure_recovery(folder)
            with controller.lease("deepseek4b"), controller.lease("mimo9b"):
                self.assertEqual(sum(controller.active.values()), 2)
                with self.assertRaisesRegex(AdmissionError, "MODEL_RESOURCE_LEASE_BUSY"):
                    with training_execution_lock(folder, "qwen35"):
                        self.fail("training overlapped distilled inference")
            with training_execution_lock(folder, "qwen35"):
                with self.assertRaisesRegex(AdmissionError, "MODEL_RESOURCE_LEASE_BUSY"):
                    controller.acquire("qwen38")
            with controller.lease("qwen38"):
                self.assertEqual(controller.active["qwen38"], 1)
