import unittest

from runtime.mimo_public_inference import (
    completion_verification_guidance,
    detect_tool_call_streak,
    failure_recovery_guidance,
    select_effort_profile,
    tool_call_signature,
)


def assistant(name, arguments):
    return {
        "role": "assistant",
        "tool_calls": [{"id": "ignored", "function": {"name": name, "arguments": arguments}}],
    }


class PublicLoopStreakTests(unittest.TestCase):
    def test_signature_normalizes_json_arguments_and_ignores_call_id(self):
        first = tool_call_signature([assistant("read", '{"offset": 1, "file_path": "a"}')])
        second = tool_call_signature([assistant("read", '{"file_path":"a","offset":1}')])
        self.assertEqual(first, second)

    def test_three_identical_calls_are_detected(self):
        result = detect_tool_call_streak([
            assistant("bash", {"command": "npm test"}),
            assistant("bash", {"command": "npm test"}),
            assistant("bash", {"command": "npm test"}),
        ])
        self.assertIsNotNone(result)
        self.assertEqual(result["length"], 3)
        self.assertIn("loop-streak.ts", result["asset"]["component"])

    def test_changed_argument_breaks_streak(self):
        result = detect_tool_call_streak([
            assistant("read", {"file_path": "a", "offset": 1}),
            assistant("read", {"file_path": "a", "offset": 21}),
            assistant("read", {"file_path": "a", "offset": 41}),
        ])
        self.assertIsNone(result)

    def test_invalid_trigger_is_rejected(self):
        with self.assertRaises(ValueError):
            detect_tool_call_streak([], trigger_count=1)


class PublicEffortAdapterTests(unittest.TestCase):
    def test_effort_level_maps_to_supported_local_controls(self):
        result = select_effort_profile(
            "Implement and debug a multi-file repository change, then run tests and verify the regression.",
            8, 20, 768, 16384)
        self.assertEqual(result["level"], "high")
        self.assertEqual(result["initial_step_limit"], 12)
        self.assertEqual(result["initial_max_tokens"], 1152)
        self.assertEqual(result["wire_controls"], ["native_loop_step_limit", "max_tokens"])
        self.assertNotIn("reasoning_effort", result["wire_controls"])

    def test_simple_task_stays_at_low_effort(self):
        result = select_effort_profile("Explain this function", 8, 20, 768, 16384)
        self.assertEqual(result["level"], "low")
        self.assertEqual(result["initial_max_tokens"], 768)

    def test_effort_adapter_rejects_invalid_budget(self):
        with self.assertRaises(ValueError):
            select_effort_profile("fix a bug", 8, 20, 16384, 8192)

    def test_failure_guidance_is_bound_to_public_skill_and_is_actionable(self):
        result = failure_recovery_guidance()
        self.assertEqual(result["public_asset"]["skill"], "systematic-debugging")
        self.assertIn("actual output", result["message"])
        self.assertIn("skill_search", result["message"])

    def test_completion_guidance_preserves_unknown_and_uses_public_skill(self):
        result = completion_verification_guidance()
        self.assertEqual(result["public_asset"]["skill"], "verification-before-completion")
        self.assertIn("preserve UNKNOWN", result["message"])
        self.assertIn("without regenerating", result["message"])


if __name__ == "__main__":
    unittest.main()
