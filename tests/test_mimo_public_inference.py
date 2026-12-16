import unittest

from runtime.mimo_public_inference import detect_tool_call_streak, tool_call_signature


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


if __name__ == "__main__":
    unittest.main()
