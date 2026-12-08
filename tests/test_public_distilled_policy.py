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
        self.assertEqual(self.policy["max_active"], 4)
        self.assertTrue(self.policy["parent_cpu_shared"])
        self.assertFalse(any(s.get("exclusive_inference") for s in self.specs.values()))
        self.assertEqual(len({s["gate_port"] for s in self.specs.values()}), 4)
        for name, spec in self.specs.items():
            self.assertEqual(spec["model_id"], "/models/" + weights[name]["file"])
            self.assertRegex(weights[name]["sha256"], r"^[a-f0-9]{64}$")
            self.assertEqual(spec["backend_socket"], "/run/ai-core-backend/" + name + ".sock")
            self.assertEqual(spec["cpu_limit"], 3)
            self.assertEqual(spec["memory_limit_bytes"], (9 if name == "mimo9b" else 6) * 1024**3)

    def test_healthcheck_uses_the_same_private_socket_as_the_gate(self):
        import yaml
        services = yaml.safe_load((ROOT / "compose.runtime.distilled.yml").read_text())["services"]
        for name, spec in self.specs.items():
            with self.subTest(model=name):
                self.assertEqual(services[name]["healthcheck"]["test"], [
                    "CMD", "curl", "--fail", "--silent", "--show-error",
                    "--unix-socket", spec["backend_socket"], "http://localhost/health",
                ])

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
        controller = Coordinator(self.specs, driver, max_loaded=4, max_active=4,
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
        controller = Coordinator(self.specs, driver, max_loaded=4, max_active=4)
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
            controller = Coordinator(self.specs, FakeDriver(tuple(self.specs)), max_loaded=4, max_active=4)
            controller.configure_recovery(folder)
            with controller.lease("deepseek4b"), controller.lease("qwen38"):
                self.assertEqual(sum(controller.active.values()), 2)
                with self.assertRaisesRegex(AdmissionError, "MODEL_RESOURCE_LEASE_BUSY"):
                    with training_execution_lock(folder, "qwen35"):
                        self.fail("training overlapped distilled inference")
            with training_execution_lock(folder, "qwen35"):
                with self.assertRaisesRegex(AdmissionError, "MODEL_RESOURCE_LEASE_BUSY"):
                    controller.acquire("qwen38")
            with controller.lease("qwen38"):
                self.assertEqual(controller.active["qwen38"], 1)

    def test_all_distinct_models_can_overlap_and_release_independently(self):
        from test_model_gate import FakeDriver
        from contextlib import ExitStack
        controller = Coordinator(self.specs, FakeDriver(tuple(self.specs)), max_loaded=4, max_active=4)
        with ExitStack() as stack:
            for name in self.specs:
                stack.enter_context(controller.lease(name))
            self.assertEqual(sum(controller.active.values()), 4)
            with self.assertRaisesRegex(AdmissionError, "MODEL_CONCURRENCY_LIMIT"):
                controller.acquire("mimo9b")
        self.assertEqual(sum(controller.active.values()), 0)

    def test_on_demand_model_loads_during_three_warm_leases(self):
        from test_model_gate import FakeDriver
        from contextlib import ExitStack
        warm = ("deepseek4b", "qwen38", "mimo9b")
        driver = FakeDriver(warm)
        controller = Coordinator(self.specs, driver, max_loaded=4, max_active=4)
        with ExitStack() as stack:
            for model in warm:
                stack.enter_context(controller.lease(model))
            stack.enter_context(controller.lease("dasd4b"))
            self.assertEqual(sum(controller.active.values()), 4)
            self.assertEqual(driver.loaded, set(self.specs))

    def test_orphan_reserves_own_model_not_unrelated_models(self):
        from test_model_gate import FakeDriver
        controller = Coordinator(self.specs, FakeDriver(tuple(self.specs)), max_loaded=4, max_active=4)
        controller.orphaned.add("mimo9b")
        with controller.lease("deepseek4b"), controller.lease("qwen38"), controller.lease("dasd4b"):
            with self.assertRaisesRegex(AdmissionError, "ORPHANED_LEASE_RECOVERY_PENDING"):
                controller.acquire("mimo9b")

    def test_busy_model_queue_does_not_block_other_model(self):
        from test_model_gate import FakeDriver
        controller = Coordinator(self.specs, FakeDriver(tuple(self.specs)), max_loaded=4, max_active=4)
        ticket = object()
        controller.waiters.append(ticket)
        controller.waiter_models[ticket] = "mimo9b"
        controller.waiter_clients[ticket] = "client"
        with controller.lease("qwen38"):
            self.assertEqual(controller.active["qwen38"], 1)
        self.assertIs(controller._next_waiter("mimo9b"), ticket)

    def test_shared_cpu_rejects_wrong_parent_quota_or_memory_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "ai"
            folder.mkdir()
            for quota, high, maximum in ((9,34,36),(6,35,36),(6,34,40),(6,26,36)):
                (folder / "cpu.max").write_text(f"{quota*100000} 100000")
                (folder / "memory.high").write_text(str(high * 1024**3))
                (folder / "memory.max").write_text(str(maximum * 1024**3))
                with self.assertRaisesRegex(AdmissionError,"SHARED_PARENT_BUDGET_INVALID"):
                    verify_parent_budget(self.specs, self.policy, cgroup_root=Path(tmp), control_group="/ai")

    def test_shared_cpu_requires_parent_bound_compose(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "compose.yaml"
            p.write_text((ROOT/"compose.runtime.distilled.yml").read_text().replace("cgroup_parent: ai-core.slice", "cgroup_parent: other.slice", 1))
            with self.assertRaisesRegex(ValueError,"SHARED_CPU_BACKEND_NOT_PARENT_BOUND"):
                model_specs_from_compose(p,self.policy)

    def test_exclusive_policy_rejects_non_boolean(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"policy.yaml"
            p.write_text((ROOT/"runtime/model-policy.distilled.yaml").read_text().replace("    warm: true","    warm: true\n    exclusive_inference: 1",1))
            with self.assertRaisesRegex(ValueError,"INVALID_EXCLUSIVE_INFERENCE_POLICY"):
                load_policy(p)

    def transition_profile(self, folder):
        import yaml
        policy = yaml.safe_load((ROOT / "runtime/model-policy.distilled.yaml").read_text())
        old = yaml.safe_load((ROOT / "runtime/model-policy.yaml").read_text())
        policy["models"].update({m: {**item, "warm": False} for m, item in old["models"].items()})
        compose = yaml.safe_load((ROOT / "compose.runtime.distilled.yml").read_text())
        compose["services"].update(yaml.safe_load((ROOT / "compose.runtime.yml").read_text())["services"])
        policy_path = folder / "policy.yaml"
        compose_path = folder / "compose.yaml"
        policy_path.write_text(yaml.safe_dump(policy))
        compose_path.write_text(yaml.safe_dump(compose))
        return policy_path, compose_path

    def test_existing_transition_profile_keeps_four_model_leases_and_cold_legacy_routes(self):
        from contextlib import ExitStack
        from test_model_gate import FakeDriver
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            policy_path, compose_path = self.transition_profile(folder)
            policy = load_policy(policy_path)
            specs = model_specs_from_compose(compose_path, policy)
            self.assertEqual(set(specs), set(self.specs) | {"coder", "qwen35"})
            self.assertEqual({m for m, s in specs.items() if s["warm"]}, {"deepseek4b","qwen38","mimo9b"})
            cg = folder / "ai"
            cg.mkdir()
            (cg / "memory.max").write_text(str(36 * 1024**3))
            (cg / "memory.high").write_text(str(34 * 1024**3))
            (cg / "cpu.max").write_text("600000 100000")
            budget = verify_parent_budget(specs, policy, cgroup_root=folder, control_group="/ai")
            self.assertEqual(budget["selected_cpu_ceiling"], 6)
            self.assertLessEqual(budget["selected_memory_ceiling"], 34 * 1024**3)
            warm = {m for m, s in specs.items() if s["warm"]}
            driver = FakeDriver(tuple(warm))
            controller = Coordinator(specs, driver, max_loaded=4, max_active=4, restore_warm=True)
            with ExitStack() as stack:
                for m in self.specs:
                    stack.enter_context(controller.lease(m))
                self.assertEqual(sum(controller.active.values()), 4)
                self.assertEqual(driver.loaded, set(self.specs))
            with controller.lease("dasd4b"):
                with self.assertRaisesRegex(AdmissionError,"ALL_RESIDENT_MODELS_LEASED"):
                    controller.acquire("coder")
                self.assertEqual(driver.loaded, set(self.specs))
            with controller.lease("coder"):
                self.assertEqual(driver.loaded, warm | {"coder"})
                with self.assertRaisesRegex(AdmissionError,"ALL_RESIDENT_MODELS_LEASED"):
                    controller.acquire("dasd4b")
            with controller.lease("dasd4b"):
                self.assertEqual(driver.loaded, set(self.specs))

    def test_shared_transition_rejects_unapproved_models_legacy_warm_and_wrong_slots(self):
        import yaml
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            p, _ = self.transition_profile(folder)
            original = p.read_text()
            for change in ("legacy_warm", "unexpected", "slots"):
                policy = yaml.safe_load(original)
                if change == "legacy_warm":
                    policy["models"]["coder"]["warm"] = True
                elif change == "unexpected":
                    policy["models"]["other"] = {"warm": False, "gate_port": 18199}
                else:
                    policy["max_active"] = 2
                p.write_text(yaml.safe_dump(policy))
                with self.assertRaisesRegex(ValueError, "INVALID_SHARED_PARENT_CPU_POLICY"):
                    load_policy(p)

    def test_transition_does_not_admit_unaccounted_backends_or_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, compose = self.transition_profile(Path(tmp))
            specs = model_specs_from_compose(compose, load_policy(p))
            driver = ExistingContainerDriver(compose)
            driver._run = Mock(return_value="ai-coder\nai-deepseek4b")
            driver.assert_retired_backends_stopped(specs)
            for running, error in (("ai-granite", "RETIRED_BACKEND_STILL_RUNNING"),
                                   ("ai-core-training-owner", "TRAINING_OWNER_STILL_RUNNING")):
                driver._run = Mock(return_value=running)
                with self.assertRaisesRegex(AdmissionError, error):
                    driver.assert_retired_backends_stopped(specs)
