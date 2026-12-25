import json
import unittest
from pathlib import Path

from runtime.mimo_given_input_difficulty import (
    build_disposable_llama_server_argv_from_plan,
    extract_given_input_difficulty_features,
    plan_given_input_thinking_budget,
)
from runtime.mimo_public_inference import (
    STAGE1_LOCKED_SAMPLING,
    build_stage1_inference_support_wire,
    build_template_sampling_cache_receipt,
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


class PublicInferenceSupportWireTests(unittest.TestCase):
    def test_default_wire_sends_thinking_cache_and_timings_only(self):
        request, receipt = build_stage1_inference_support_wire(enable_thinking=True)
        self.assertEqual(
            request,
            {
                "cache_prompt": True,
                "timings_per_token": True,
                "chat_template_kwargs": {"enable_thinking": True},
            },
        )
        self.assertNotIn("reasoning_format", request)
        self.assertNotIn("reasoning_budget", request)
        self.assertIn("enable_thinking=True", receipt["reasoning_field"])
        self.assertIn("reasoning_format", receipt["request_fields_not_sent"])
        self.assertIn("reasoning_budget", receipt["request_fields_not_sent"])
        self.assertIn("reasoning_budget_tokens", receipt["request_fields_not_sent"])

    def test_per_request_reasoning_format_is_sent_when_set(self):
        request, receipt = build_stage1_inference_support_wire(
            enable_thinking=True,
            env={"MIMO_REASONING_FORMAT": "deepseek"},
        )
        self.assertEqual(request["reasoning_format"], "deepseek")
        self.assertEqual(receipt["request_fields_sent"]["reasoning_format"], "deepseek")
        self.assertIn("reasoning_format='deepseek'", receipt["reasoning_field"])

    def test_server_cli_budget_intent_recorded_not_sent(self):
        request, receipt = build_stage1_inference_support_wire(
            enable_thinking=False,
            env={"MIMO_SERVER_REASONING_BUDGET": "-1", "MIMO_REASONING_BUDGET": "128"},
        )
        self.assertNotIn("reasoning_budget", request)
        self.assertEqual(receipt["server_cli_budget_intent"], -1)
        self.assertEqual(
            receipt["public_basis"]["reasoning_budget"]["application_status"],
            "request_field_reachability_verified_application_unverified",
        )
        self.assertFalse(receipt["public_basis"]["reasoning_budget"]["claimed_applied"])
        self.assertNotIn("reasoning_budget_tokens", request)

    def test_reasoning_budget_omitted_by_default(self):
        request, receipt = build_stage1_inference_support_wire(enable_thinking=True)
        self.assertNotIn("reasoning_budget", request)
        self.assertNotIn("reasoning_budget_tokens", request)
        budget_meta = receipt["public_basis"]["reasoning_budget"]
        self.assertTrue(budget_meta["short_probe_http_not_rejected"])
        self.assertFalse(budget_meta["claimed_applied"])
        self.assertEqual(budget_meta["application_status"], "request_field_reachability_verified_application_unverified")
        self.assertFalse(budget_meta["per_request_tokens_wire_enabled"])

    def test_reasoning_reachability_distinguishes_source_from_legacy_probe(self):
        # The tracked probe used the rejected legacy JSON field; its HTTP 200
        # is not canonical field enforcement. Verify the receipt describes it.
        root = Path(__file__).resolve().parents[1]
        probe_dir = root / "evidence/stage1_per_request_probe_20261219T000000Z"
        body = json.loads((probe_dir / "reasoning_budget_32_request.json").read_text())
        summary = json.loads((probe_dir / "probe_summary.json").read_text())
        self.assertIn("reasoning_budget", body)
        self.assertNotIn("reasoning_budget_tokens", body)
        self.assertEqual(summary["reasoning_budget_per_request_applied"],
                         "unknown_requires_thinking_item_mechanism_check")
        _, receipt = build_stage1_inference_support_wire(enable_thinking=True, env={})
        meta = receipt["public_basis"]["reasoning_budget"]
        self.assertEqual(meta["short_probe_request_field"], "reasoning_budget")
        self.assertFalse(meta["short_probe_canonical_field_tested"])
        self.assertEqual(meta["source_reachability"], {
            "commit": "e2dd959de",
            "path": "tools/server/server-common.cpp",
            "lines": "1737-1751",
            "conditional_on": "thinking_end_tags_nonempty",
        })
        self.assertFalse(meta["claimed_applied"])

    def test_reasoning_budget_tokens_sent_when_wire_env_set(self):
        request, receipt = build_stage1_inference_support_wire(
            enable_thinking=True,
            env={
                "MIMO_PER_REQUEST_REASONING_BUDGET_TOKENS_WIRE": "1",
                "MIMO_REASONING_BUDGET_TOKENS": "128",
            },
        )
        self.assertEqual(request["reasoning_budget_tokens"], 128)
        self.assertNotIn("reasoning_budget", request)
        self.assertFalse(receipt["public_basis"]["reasoning_budget"]["claimed_applied"])

    def test_invalid_per_request_format_is_rejected(self):
        with self.assertRaises(ValueError):
            build_stage1_inference_support_wire(
                enable_thinking=True,
                env={"MIMO_REASONING_FORMAT": "not-a-format"},
            )

    def test_wire_receipt_includes_template_sampling_and_help_flags(self):
        _, receipt = build_stage1_inference_support_wire(enable_thinking=True)
        tsc = receipt["template_sampling_cache"]
        self.assertEqual(tsc["stage1_locked_sampling"], STAGE1_LOCKED_SAMPLING)
        self.assertTrue(tsc["per_request_template_sampling"]["cache_prompt"])
        self.assertIn("cache_reuse", tsc["help_verified_flags"])
        self.assertIn("jinja", tsc["help_verified_flags"])
        self.assertIn("--reasoning-budget N", receipt["server_cli_controls"]["reasoning_budget"])

    def test_server_cache_and_jinja_intents_are_receipted(self):
        receipt = build_template_sampling_cache_receipt(
            enable_thinking=False,
            env={
                "MIMO_SERVER_CACHE_REUSE": "256",
                "MIMO_SERVER_JINJA": "off",
                "MIMO_SERVER_REASONING": "auto",
            },
        )
        self.assertEqual(receipt["server_cli_intent"]["cache_reuse"]["argv"], ["--cache-reuse", "256"])
        self.assertEqual(receipt["server_cli_intent"]["jinja"]["argv"], ["--no-jinja"])

    def test_given_input_plan_is_dynamic_not_fixed_32(self):
        question = (
            "Given 15 days with average wage $90, first 7 days average $87, "
            "last 7 days average $92, find the wage on day 8."
        )
        _, receipt = build_stage1_inference_support_wire(
            enable_thinking=True,
            given_input_question_text=question,
            completion_max_tokens=768,
        )
        plan = receipt["thinking_budget_plan"]
        self.assertNotEqual(plan["server_cli_reasoning_budget_intent"], 32)
        self.assertEqual(plan["budget_source"], "difficulty_dependent_dynamic")
        self.assertGreaterEqual(plan["answer_token_reserve"], 96)
        self.assertLessEqual(
            plan["thinking_token_ceiling_estimate"],
            768 - plan["answer_token_reserve"],
        )
        self.assertFalse(plan["per_request_reasoning_budget"]["claimed_applied"])

    def test_env_cli_override_wins_over_dynamic_plan(self):
        question = "What is 2+2?"
        _, receipt = build_stage1_inference_support_wire(
            enable_thinking=True,
            given_input_question_text=question,
            completion_max_tokens=512,
            env={"MIMO_SERVER_REASONING_BUDGET": "256"},
        )
        plan = receipt["thinking_budget_plan"]
        self.assertEqual(plan["server_cli_reasoning_budget_intent"], 256)
        self.assertEqual(plan["budget_source"], "env_override_MIMO_SERVER_REASONING_BUDGET")


class GivenInputDifficultyTests(unittest.TestCase):
    def test_short_question_scores_low(self):
        features = extract_given_input_difficulty_features("Define photosynthesis in one sentence.")
        self.assertEqual(features["level"], "low")
        self.assertEqual(features["signals"]["number_count"], 0)

    def test_percent_remaining_and_named_actors_raise_tier(self):
        features = extract_given_input_difficulty_features(
            "In a class of 20 students, 20% enrolled in dance, 25% of the remaining enrolled in jazz, "
            "and the rest hip-hop. What percentage enrolled in hip-hop?"
        )
        self.assertIn(features["level"], ("medium", "high"))
        self.assertTrue(features["signals"]["percent_chain"])
        self.assertTrue(features["signals"]["quantity_query"])

    def test_letter_concat_and_coin_flip_are_high(self):
        concat = extract_given_input_difficulty_features(
            'Take the last letters of each words in "Amy Bob" and concatenate them'
        )
        coin = extract_given_input_difficulty_features(
            "A coin is heads up. Ana does not flip the coin. Ben does not flip the coin. "
            "Cal does not flip the coin. Dee does not flip the coin. Is the coin still heads up?"
        )
        self.assertEqual(concat["level"], "high")
        self.assertTrue(concat["signals"]["letter_concat_task"])
        self.assertEqual(coin["level"], "high")
        self.assertTrue(coin["signals"]["coin_flip_logic"])

    def test_plan_preserves_not_adopted_fixed_32_note(self):
        plan = plan_given_input_thinking_budget(
            question_text="Prove the inequality holds for all n.",
            completion_max_tokens=900,
        )
        self.assertIn("NOT_ADOPTED", plan["not_adopted_reference"]["fixed_cli_or_per_request_32"])
        self.assertIn(
            "CONNECTED_NOT_MEASURED",
            plan["not_adopted_reference"]["dynamic_thinking_budget_policy"],
        )
        self.assertNotEqual(plan["server_cli_reasoning_budget_intent"], 32)

    def test_disposable_argv_includes_reasoning_budget_recorded_only(self):
        plan = plan_given_input_thinking_budget(
            question_text="There were 6 roses. There are now 16 roses. How many roses were added?",
            completion_max_tokens=512,
        )
        cache_receipt = build_template_sampling_cache_receipt(
            enable_thinking=True,
            env={"MIMO_SERVER_CACHE_REUSE": "128", "MIMO_SERVER_JINJA": "on"},
        )
        bundle = build_disposable_llama_server_argv_from_plan(
            plan,
            model_path="/models/example.gguf",
            template_sampling_cache_receipt=cache_receipt,
            port=8011,
        )
        self.assertTrue(bundle["recorded_only"])
        self.assertFalse(bundle["application_claimed"])
        self.assertIn("--reasoning-budget", bundle["argv"])
        self.assertIn(str(plan["server_cli_reasoning_budget_intent"]), bundle["argv"])
        self.assertIn("--cache-reuse", bundle["argv"])

    def test_locked_appendix_verbatim_histogram_has_spread(self):
        gold_path = Path(
            "/home/admin1/mimo-phase-b-20261217/bench/stage1_published_appendix_gold_lock.json"
        )
        if not gold_path.is_file():
            self.skipTest("gold lock fixture unavailable on this host")
        items = json.loads(gold_path.read_text())["included_items"]
        self.assertEqual(len(items), 16)
        levels: set[str] = set()
        budgets: set[int] = set()
        for item in items:
            plan = plan_given_input_thinking_budget(
                question_text=item["verbatim_q"],
                completion_max_tokens=768,
            )
            levels.add(plan["difficulty"]["level"])
            budgets.add(plan["server_cli_reasoning_budget_intent"])
            self.assertNotIn("gold", plan["difficulty"]["signals"])
        self.assertGreaterEqual(len(levels), 3)
        self.assertGreaterEqual(len(budgets), 3)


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
        self.assertIn("chat_template_kwargs.enable_thinking", result["reasoning_field"])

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
