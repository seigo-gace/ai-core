import json
import unittest
from pathlib import Path
from unittest.mock import Mock

from runtime.model_gate import AdmissionError, ExistingContainerDriver, load_policy, model_specs_from_compose

ROOT = Path(__file__).resolve().parents[1]

class PublicDistilledPolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = load_policy(ROOT / "runtime/model-policy.distilled.yaml")
        self.specs = model_specs_from_compose(ROOT / "compose.runtime.distilled.yml", self.policy)

    def test_pinned_weights_and_private_independent_routes(self):
        weights = json.loads((ROOT / "runtime/distilled-weights.json").read_text())["models"]
        self.assertEqual(set(weights), set(self.specs))
        self.assertEqual(set(self.specs), {"deepseek4b", "qwen38", "mimo9b", "dasd4b"})
        self.assertEqual({m for m, s in self.specs.items() if s["warm"]}, {"deepseek4b", "mimo9b"})
        self.assertEqual(self.policy["max_resident"], 2)
        self.assertEqual(self.policy["max_active"], 2)
        self.assertEqual(len({s["gate_port"] for s in self.specs.values()}), 4)
        for name, spec in self.specs.items():
            self.assertEqual(spec["model_id"], "/models/" + weights[name]["file"])
            self.assertRegex(weights[name]["sha256"], r"^[a-f0-9]{64}$")
            self.assertEqual(spec["backend_socket"], "/run/ai-core-backend/" + name + ".sock")
            self.assertEqual(spec["cpu_limit"], 3)
            self.assertEqual(spec["memory_limit_bytes"], 9 * 1024**3)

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
