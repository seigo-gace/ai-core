import unittest

from runtime.mimo_stage1_reasoning_observer import build_reasoning_observation


class ReasoningObserverTests(unittest.TestCase):
    def test_budget_forced_end_is_observed_only_when_single_request_matches(self):
        observation = build_reasoning_observation(
            [
                "COM_TRC activated, budget=128 tokens",
                "COM_TRC budget exhausted, forcing end sequence",
                "COM_TRC forced sequence complete, done",
            ],
            request_identity={"container_name": "bench", "probe_count": 1},
            single_request_container=True,
            requested_budget_tokens=128,
        )
        self.assertTrue(observation["trace_budget_matches_request"])
        self.assertFalse(observation["request_attribution_verified"])
        self.assertTrue(observation["request_attribution_conditional"])
        self.assertFalse(observation["control_effect_observed"])
        self.assertTrue(observation["trace_terminal_observed_conditional"])
        self.assertEqual(observation["terminal_effect"], "budget_forced_end")
        self.assertEqual(observation["application_status"], "budget_forced_end_trace_observed_conditional")
        self.assertFalse(observation["claimed_applied"])
        self.assertIsNone(observation["remaining_tokens"])

    def test_natural_end_is_distinguished_from_budget_forced_end(self):
        observation = build_reasoning_observation(
            [
                "COM_TRC activated, budget=1024 tokens",
                "COM_TRC deactivated (natural end)",
            ],
            request_identity={"container_name": "bench", "probe_count": 1},
            single_request_container=True,
            requested_budget_tokens=1024,
        )
        self.assertFalse(observation["control_effect_observed"])
        self.assertTrue(observation["trace_terminal_observed_conditional"])
        self.assertEqual(observation["terminal_effect"], "natural_end")
        self.assertEqual(observation["application_status"], "natural_end_trace_observed_conditional")

    def test_repeated_posts_do_not_establish_per_request_attribution(self):
        observation = build_reasoning_observation(
            [
                "COM_TRC activated, budget=512 tokens",
                "COM_TRC deactivated (natural end)",
                "COM_TRC activated, budget=512 tokens",
                "COM_TRC deactivated (natural end)",
                "COM_TRC activated, budget=512 tokens",
                "COM_TRC deactivated (natural end)",
            ],
            request_identity={"container_name": "bench", "generate_call_count": 3},
            single_request_container=True,
            requested_budget_tokens=512,
        )
        self.assertTrue(observation["trace_budget_matches_request"])
        self.assertFalse(observation["request_attribution_conditional"])
        self.assertFalse(observation["control_effect_observed"])
        self.assertFalse(observation["trace_terminal_observed_conditional"])
        self.assertIsNone(observation["terminal_effect"])
        self.assertEqual(observation["activated_budget_tokens"], [512, 512, 512])

    def test_mismatch_and_multi_probe_remain_unverified(self):
        observation = build_reasoning_observation(
            [
                "COM_TRC activated, budget=128 tokens",
                "COM_TRC budget exhausted, forcing end sequence",
            ],
            request_identity={"container_name": "bench", "probe_count": 2},
            single_request_container=False,
            requested_budget_tokens=None,
        )
        self.assertFalse(observation["trace_budget_matches_request"])
        self.assertFalse(observation["request_attribution_verified"])
        self.assertFalse(observation["control_effect_observed"])
        self.assertIsNone(observation["terminal_effect"])
        self.assertEqual(observation["application_status"], "trace_observed_application_unverified")


if __name__ == "__main__":
    unittest.main()
