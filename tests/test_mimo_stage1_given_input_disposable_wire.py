import json
import unittest
from collections import Counter
from pathlib import Path

from runtime.mimo_stage1_given_input_disposable_wire import (
    DEFAULT_GIVEN_INPUT_PLANNING_MAX_TOKENS,
    STAGE1_LOCKED_DISPOSABLE_BASELINE,
    assemble_stage1_disposable_llama_server_argv,
    build_given_input_item_disposable_receipt,
    build_stage1_given_input_disposable_path_receipt,
    plan_per_item_server_restart_schedule,
    select_mixed_set_single_server_cli_budget,
)
from runtime.mimo_given_input_difficulty import plan_given_input_thinking_budget


class MixedSetSingleServerBudgetTests(unittest.TestCase):
    def test_max_budget_across_mixed_intents(self):
        low = plan_given_input_thinking_budget(
            question_text="Mom buys 70 shirts in 14 packages. How many per package?",
            completion_max_tokens=768,
        )
        high = plan_given_input_thinking_budget(
            question_text=(
                'Take the last letters of each words in "Amy Bob Cal Dee" and concatenate them'
            ),
            completion_max_tokens=768,
        )
        picked = select_mixed_set_single_server_cli_budget([low, high])
        self.assertEqual(picked["selected_server_cli_reasoning_budget_intent"], 512)
        self.assertEqual(picked["server_cli_argv"], ["--reasoning-budget", "512"])
        self.assertTrue(picked["recorded_only"])
        self.assertFalse(picked["application_claimed"])
        self.assertIn("per-request", picked["per_request_budget_not_per_item"].casefold())
        self.assertEqual(picked["default_mode_on_disposable_path"], "per_item_server_restart")

    def test_negative_one_dominates_max_rule(self):
        plans = [
            {"schema": "ai-core.mimo-given-input-thinking-budget-plan/v1", "server_cli_reasoning_budget_intent": 128, "server_cli_argv": ["--reasoning-budget", "128"]},
            {"schema": "ai-core.mimo-given-input-thinking-budget-plan/v1", "server_cli_reasoning_budget_intent": -1, "server_cli_argv": ["--reasoning-budget", "-1"]},
        ]
        picked = select_mixed_set_single_server_cli_budget(plans)
        self.assertEqual(picked["selected_server_cli_reasoning_budget_intent"], -1)

    def test_restart_schedule_preserves_per_item_budgets(self):
        plans = [
            plan_given_input_thinking_budget(
                question_text="There were 6 roses. There are now 16. How many were added?",
                completion_max_tokens=512,
            ),
            plan_given_input_thinking_budget(
                question_text="A coin is heads up. Ana does not flip the coin. Ben does not flip the coin. "
                "Cal does not flip the coin. Dee does not flip the coin. Is the coin still heads up?",
                completion_max_tokens=512,
            ),
        ]
        schedule = plan_per_item_server_restart_schedule(plans)
        self.assertEqual(schedule["mode"], "per_item_server_restart")
        self.assertEqual(len(schedule["items"]), 2)
        self.assertNotEqual(
            schedule["items"][0]["server_cli_reasoning_budget_intent"],
            schedule["items"][1]["server_cli_reasoning_budget_intent"],
        )


class GivenInputDisposablePathReceiptTests(unittest.TestCase):
    def test_item_receipt_defaults_planning_to_1024(self):
        receipt = build_given_input_item_disposable_receipt(
            verbatim_question="How many bales did he store in the barn?",
            enable_thinking=True,
        )
        self.assertEqual(
            receipt["thinking_budget_plan"]["completion_max_tokens"],
            DEFAULT_GIVEN_INPUT_PLANNING_MAX_TOKENS,
        )

    def test_item_receipt_builds_plan_without_per_request_budget(self):
        receipt = build_given_input_item_disposable_receipt(
            verbatim_question="How many bales did he store in the barn?",
            enable_thinking=True,
        )
        self.assertFalse(receipt["production_harness_wire"])
        self.assertTrue(receipt["recorded_only"])
        self.assertFalse(receipt["application_claimed"])
        self.assertIn("thinking_budget_plan", receipt)
        self.assertNotIn(
            "reasoning_budget",
            receipt["request_fields"],
        )
        self.assertIsNotNone(receipt["public_inference_support"]["thinking_budget_plan"])

    def test_disposable_path_single_server_for_locked_sixteen(self):
        gold_path = Path(
            "/home/admin1/mimo-phase-b-20261217/bench/stage1_published_appendix_gold_lock.json"
        )
        if not gold_path.is_file():
            self.skipTest("gold lock fixture unavailable on this host")
        questions = [item["verbatim_q"] for item in json.loads(gold_path.read_text())["included_items"]]
        self.assertEqual(len(questions), 16)
        path_receipt = build_stage1_given_input_disposable_path_receipt(
            verbatim_questions=questions,
            enable_thinking=True,
            mixed_set_server_mode="single_server_max_budget",
        )
        self.assertTrue(path_receipt["stage1_given_input_disposable_wire"])
        self.assertFalse(path_receipt["production_harness_wire"])
        self.assertFalse(path_receipt["production_gate_wire"])
        self.assertIn("CONNECTED_NOT_MEASURED", path_receipt["dynamic_thinking_budget_policy"])
        mixed = path_receipt["mixed_set_single_server_cli_budget"]
        self.assertEqual(mixed["selected_server_cli_reasoning_budget_intent"], 512)
        self.assertNotEqual(mixed["selected_server_cli_reasoning_budget_intent"], 32)
        bundle = path_receipt["disposable_llama_server_argv"]
        self.assertFalse(bundle["application_claimed"])
        self.assertIn("--reasoning-budget", bundle["argv"])
        self.assertIn("512", bundle["argv"])
        self.assertIn("-c", bundle["argv"])
        self.assertIn("16384", bundle["argv"])
        self.assertTrue(path_receipt["mixed_set_single_server_cli_budget"]["difficulty_dependent_per_item_collapsed"])

    def test_default_path_is_per_item_restart_for_locked_sixteen(self):
        gold_path = Path(
            "/home/admin1/mimo-phase-b-20261217/bench/stage1_published_appendix_gold_lock.json"
        )
        if not gold_path.is_file():
            self.skipTest("gold lock fixture unavailable on this host")
        questions = [item["verbatim_q"] for item in json.loads(gold_path.read_text())["included_items"]]
        path_receipt = build_stage1_given_input_disposable_path_receipt(
            verbatim_questions=questions,
            enable_thinking=True,
        )
        self.assertEqual(path_receipt["mixed_set_server_mode"], "per_item_server_restart")
        self.assertEqual(path_receipt["default_mixed_set_server_mode"], "per_item_server_restart")
        self.assertIsInstance(path_receipt["disposable_llama_server_argv"], list)
        self.assertEqual(len(path_receipt["disposable_llama_server_argv"]), 16)
        budgets = Counter(
            schedule["server_cli_reasoning_budget_intent"]
            for schedule in path_receipt["per_item_server_restart_schedule"]["items"]
        )
        self.assertEqual(dict(budgets), {128: 1, 320: 9, 512: 6})

    def test_stage1_locked_argv_and_per_request_fields(self):
        bundle = assemble_stage1_disposable_llama_server_argv(reasoning_budget_intent=320)
        argv = bundle["argv"]
        self.assertIn("-t", argv)
        self.assertIn("6", argv)
        self.assertIn("-fa", argv)
        self.assertIn("on", argv)
        self.assertIn("--temp", argv)
        self.assertIn("0.4", argv)
        self.assertIn("--seed", argv)
        self.assertIn("1", argv)
        self.assertEqual(bundle["per_request_locked_completion"]["max_tokens"], 1024)
        self.assertEqual(
            bundle["docker_runtime_note"]["cpuset"],
            STAGE1_LOCKED_DISPOSABLE_BASELINE["docker_cpuset_note"],
        )
        self.assertEqual(bundle["locked_sampling"]["source_of_truth"], "http_per_request")
        self.assertIn("additive", bundle["server_cli_sampling_additive"]["relationship_to_165737Z_docker_args"])
        self.assertFalse(bundle["application_claimed"])

    def test_disposable_path_restart_mode_returns_argv_per_item(self):
        path_receipt = build_stage1_given_input_disposable_path_receipt(
            verbatim_questions=[
                "Mom buys 70 shirts in 14 packages. How many per package?",
                'Take the last letters of each words in "Amy Bob" and concatenate them',
            ],
            enable_thinking=True,
        )
        self.assertIsInstance(path_receipt["disposable_llama_server_argv"], list)
        self.assertEqual(len(path_receipt["disposable_llama_server_argv"]), 2)
        budgets = [
            row["argv"][row["argv"].index("--reasoning-budget") + 1]
            for row in path_receipt["disposable_llama_server_argv"]
        ]
        self.assertNotEqual(budgets[0], budgets[1])
        self.assertIn("-ctk", path_receipt["disposable_llama_server_argv"][0]["argv"])
        self.assertNotIn("reasoning_budget", path_receipt["items"][0]["request_fields"])


if __name__ == "__main__":
    unittest.main()