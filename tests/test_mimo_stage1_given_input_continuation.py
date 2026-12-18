import json
import unittest
from pathlib import Path

from runtime.mimo_stage1_given_input_continuation import (
    DEFAULT_STAGE1_CONTINUATION_USER,
    chat_completions_input_tokens_body,
    classify_stage1_continuation_usability,
    prepare_given_input_continuation,
)

SAVED_PAYLOAD = Path(
    "/home/admin1/mimo-phase-b-20261217/bench/results/20261218T105835Z/payload_candidate_t04.json"
)
SAVED_COMPLETION = Path(
    "/home/admin1/mimo-phase-b-20261217/bench/results/20261218T105835Z/completion_mimo_t6_0-7_candidate_t04.json"
)


def _extended_messages():
    payload = json.loads(SAVED_PAYLOAD.read_text())
    completion = json.loads(SAVED_COMPLETION.read_text())
    messages = list(payload["messages"])
    assistant = (completion.get("choices") or [{}])[0].get("message") or {}
    messages.append(
        {
            "role": "assistant",
            "content": assistant.get("content") or "",
            **({"reasoning_content": assistant["reasoning_content"]} if assistant.get("reasoning_content") else {}),
        }
    )
    messages.append({"role": "user", "content": DEFAULT_STAGE1_CONTINUATION_USER})
    return messages


@unittest.skipUnless(SAVED_PAYLOAD.is_file() and SAVED_COMPLETION.is_file(), "saved bench artifacts missing")
class Stage1GivenInputContinuationTests(unittest.TestCase):
    def test_prepare_reduces_chars_and_appends_continuation_turn(self):
        messages = _extended_messages()
        projected, receipt = prepare_given_input_continuation(messages, max_user_tokens=512)
        self.assertLess(receipt["content_chars_after"], receipt["content_chars_before"])
        self.assertEqual(projected[-1]["role"], "user")
        self.assertEqual(projected[-1]["content"], DEFAULT_STAGE1_CONTINUATION_USER)
        self.assertEqual(receipt["continuation_tail_count"], 1)
        self.assertFalse(receipt["generative_native_do_compact"])
        self.assertEqual(receipt["local_compaction"]["status"], "USED")

    def test_no_duplicate_continuation_tail_when_input_already_had_it(self):
        projected, receipt = prepare_given_input_continuation(_extended_messages(), max_user_tokens=512)
        self.assertEqual(receipt["continuation_tail_count"], 1)
        tail_indices = [
            index for index, message in enumerate(projected)
            if message.get("role") == "user" and message.get("content") == DEFAULT_STAGE1_CONTINUATION_USER
        ]
        self.assertEqual(len(tail_indices), 1)
        self.assertEqual(tail_indices[-1], len(projected) - 1)

    def test_slice_receipt_recorded(self):
        _, receipt = prepare_given_input_continuation(_extended_messages(), max_user_tokens=512)
        self.assertIn(receipt["mimoagent_slice"]["status"], ("SKIPPED", "USED"))

    def test_tool_call_only_body_is_not_usable_stage1_continuation(self):
        samples = [
            '<tool_call><function=exec>tools.exec_command({cmd:"pwd"});</function></tool_call>',
            '<tool_call><function=Read><parameter=file_path>/workspace/a</parameter></function></tool_call>',
        ]
        for sample in samples:
            judged = classify_stage1_continuation_usability(sample)
            self.assertTrue(judged["content_nonempty"], sample)
            self.assertTrue(judged["tool_call_only"], sample)
            self.assertFalse(judged["usable_stage1_given_input_continuation"], sample)

    def test_input_tokens_body_includes_enable_thinking(self):
        body = chat_completions_input_tokens_body(
            model="bench",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=128,
        )
        self.assertTrue(body["chat_template_kwargs"]["enable_thinking"])
        self.assertNotIn("reasoning_budget", body)


if __name__ == "__main__":
    unittest.main()