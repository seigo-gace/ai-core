import unittest

import runtime.mimo_stage1_b13409_reasoning_budget_wire as b13409_wire

from runtime.mimo_stage1_b13409_reasoning_budget_wire import (
    B13409_REASONING_BUDGET_SOURCE_CITATIONS,
    build_per_request_reasoning_budget_check_http_body,
    strip_cli_reasoning_budget_from_server_argv,
)
from runtime.mimo_stage1_dynamic_budget_measurement_runner import (
    prepare_per_request_reasoning_budget_token_check_dry_run,
)
from runtime.mimo_stage1_given_input_disposable_wire import (
    assemble_stage1_disposable_llama_server_argv,
)


class B13409ReasoningBudgetWireTests(unittest.TestCase):
    def test_module_imports_without_runner_cycle(self):
        self.assertEqual(b13409_wire.B13409_COMMIT, "e2dd959de")

    def test_source_citations_name_canonical_field(self):
        fields = B13409_REASONING_BUDGET_SOURCE_CITATIONS["request_fields"]
        self.assertEqual(fields["canonical"], "reasoning_budget_tokens")
        self.assertEqual(fields["alias"], "thinking_budget_tokens")
        self.assertEqual(fields["rejected_legacy_name"], "reasoning_budget")

    def test_http_body_1024_uses_reasoning_budget_tokens_only(self):
        for tokens in (1024, 128):
            body = build_per_request_reasoning_budget_check_http_body(
                verbatim_question="Q?",
                reasoning_budget_tokens=tokens,
            )
            self.assertEqual(body["reasoning_budget_tokens"], tokens)
            self.assertNotIn("reasoning_budget", body)

    def test_strip_cli_reasoning_budget(self):
        argv = ["/app/llama-server", "-m", "x", "--reasoning-budget", "320", "--host", "0.0.0.0"]
        stripped = strip_cli_reasoning_budget_from_server_argv(argv)
        self.assertNotIn("--reasoning-budget", stripped)
        self.assertIn("-m", stripped)

    def test_disposable_argv_omits_cli_budget_for_per_request_check(self):
        bundle = assemble_stage1_disposable_llama_server_argv(
            reasoning_budget_intent=512,
            omit_cli_reasoning_budget=True,
        )
        self.assertTrue(bundle["cli_reasoning_budget_omitted"])
        self.assertNotIn("--reasoning-budget", bundle["argv"])

    def test_per_request_check_dry_run_plan(self):
        plan = prepare_per_request_reasoning_budget_token_check_dry_run()
        self.assertFalse(plan["claimed_applied"])
        self.assertFalse(plan["launch_performed"])
        self.assertTrue(plan["cli_reasoning_budget_omitted"])
        body = plan["http_request_body"]
        self.assertEqual(body["reasoning_budget_tokens"], 1024)
        self.assertNotIn("reasoning_budget", body)
        argv = plan["disposable_server_argv"]
        self.assertNotIn("--reasoning-budget", argv)
        container_argv = plan["docker_container_llama_argv"]
        self.assertIn("-a", container_argv)
        self.assertIn("bench", container_argv)
        self.assertIn("--host", container_argv)
        self.assertIn("0.0.0.0", container_argv)
        self.assertIn("--port", container_argv)
        self.assertIn("8080", container_argv)
        docker_preview = plan["docker_run_argv_preview"]
        self.assertIn(plan["runtime"]["image_pinned"], docker_preview)
        self.assertEqual(len(plan["http_probes"]), 2)
        for probe in plan["http_probes"]:
            self.assertIn(probe["reasoning_budget_tokens"], (1024, 128))
            self.assertNotIn("reasoning_budget", probe["http_request_body"])
        self.assertIn("unknown_problem_128_320_plan", plan)


if __name__ == "__main__":
    unittest.main()