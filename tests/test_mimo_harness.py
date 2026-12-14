import json
import sys
import unittest
from unittest.mock import patch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.mimo_harness import HarnessError, _request_kwargs, preflight_budget, _safe_messages


class FakeResponse:
    def __init__(self, value):
        self.value = value
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False
    def read(self):
        return json.dumps(self.value).encode()
    def __iter__(self):
        return iter(())


def fake_json_load(response):
    return response.value


class MimoHarnessTests(unittest.TestCase):
    def test_request_body_drops_client_only_options(self):
        result = _request_kwargs(
            {"base_url": "http://gate/v1", "api_key": "secret", "max_tokens": 512,
             "extra_headers": {"X-AI-Core-Client": "mimo-harness"}},
            {"tools": [{"type": "function"}]},
        )
        self.assertEqual(result, {"max_tokens": 512, "tools": [{"type": "function"}]})

    def test_preflight_uses_native_budget_and_does_not_clamp(self):
        with patch("runtime.mimo_harness.urllib.request.urlopen", return_value=FakeResponse({
            "context_tokens": 8192, "input_tokens": 4000,
            "output_tokens_available": 4160, "requested_max_tokens": 512,
            "effective_max_tokens": 512, "margin_tokens": 32,
        })) as opened, patch("runtime.mimo_harness.json.load", side_effect=fake_json_load):
            result = preflight_budget(
                base_url="http://127.0.0.1:18189/v1", api_key="x",
                model="/models/MiMo-V2.6-Distill-Qwen-9B-Q4_K_M.gguf",
                messages=[{"role": "user", "content": "task"}],
                request_kwargs={"max_tokens": 512},
            )
        self.assertEqual(result["input_tokens"], 4000)
        request = opened.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:18189/v1/chat/completions/input_tokens")
        self.assertEqual(request.headers["X-ai-core-client"], "mimo-harness")

    def test_preflight_rejects_insufficient_output_instead_of_shortening(self):
        with patch("runtime.mimo_harness.urllib.request.urlopen", return_value=FakeResponse({
            "context_tokens": 8192, "input_tokens": 7900,
            "output_tokens_available": 260, "requested_max_tokens": 512,
            "effective_max_tokens": 0, "margin_tokens": 32,
        })) as opened, patch("runtime.mimo_harness.json.load", side_effect=fake_json_load):
            with self.assertRaisesRegex(HarnessError, "MIMO_CONTEXT_BUDGET_EXCEEDED"):
                preflight_budget(
                    base_url="http://gate/v1", api_key="x", model="mimo",
                    messages=[], request_kwargs={"max_tokens": 512},
                )
        self.assertEqual(opened.call_count, 1)

    def test_receipt_removes_reasoning_fields_only(self):
        result = _safe_messages([{
            "role": "assistant", "content": "answer",
            "reasoning_content": "hidden",
            "tool_calls": [{"id": "call-1"}],
        }])
        self.assertEqual(result, [{"role": "assistant", "content": "answer", "tool_calls": [{"id": "call-1"}]}])


if __name__ == "__main__":
    unittest.main()
