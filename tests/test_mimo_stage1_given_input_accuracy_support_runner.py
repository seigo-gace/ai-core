import unittest

from runtime.mimo_stage1_gold_lock_given_input import (
    DEFAULT_GOLD_LOCK_PATH,
    DEFAULT_S12_RESULTS_DIR,
    load_gold_lock,
)
from runtime.mimo_stage1_given_input_accuracy_support import (
    _VERDICT_NO,
    build_first_pass_messages,
    prompts_contain_no_gold_leak,
)
from runtime.mimo_stage1_given_input_accuracy_support_runner import (
    AccuracySupportRunRefusedError,
    _LEAD_AUTH_ENV,
    execute_given_input_accuracy_support_run,
    lead_accuracy_support_run_authorized,
    prepare_given_input_accuracy_support_dry_run,
    unauthorized_run_refusal_receipt,
)


@unittest.skipUnless(
    DEFAULT_GOLD_LOCK_PATH.is_file() and DEFAULT_S12_RESULTS_DIR.is_dir(),
    "gold lock / S1-2 artifacts missing",
)
class AccuracySupportRunnerGatingTests(unittest.TestCase):
    def test_dry_run_does_not_call_generate_and_is_unauthorized_by_default(self):
        receipt = prepare_given_input_accuracy_support_dry_run(
            item_id="arxiv2305.04091v3:A1.T17:e1",
            env={},
        )
        self.assertEqual(receipt["mode"], "dry_run")
        self.assertFalse(receipt["generate_called"])
        self.assertFalse(receipt["launch_performed"])
        self.assertFalse(receipt["lead_authorization_present"])
        self.assertFalse(lead_accuracy_support_run_authorized({}))

    def test_execute_refuses_without_lead_authorization(self):
        refusal = unauthorized_run_refusal_receipt(
            item_id="arxiv2305.04091v3:A1.T17:e1",
            env={},
        )
        self.assertEqual(refusal["mode"], "refused")
        self.assertFalse(refusal["generate_called"])

        def boom(_messages):
            raise AssertionError("generate must not be called when unauthorized")

        with self.assertRaises(AccuracySupportRunRefusedError):
            execute_given_input_accuracy_support_run(
                "arxiv2305.04091v3:A1.T17:e1",
                generate=boom,
                env={},
            )

    def test_locked_sixteen_first_pass_prompts_exclude_gold_values(self):
        gold = load_gold_lock()
        for item in gold["included_items"]:
            messages = build_first_pass_messages(item["verbatim_q"])
            texts = [m["content"] for m in messages]
            joined = "\n".join(texts)
            self.assertTrue(prompts_contain_no_gold_leak(texts), item["id"])
            self.assertIn(item["verbatim_q"], joined)
            note = str(item.get("computation_note") or "")
            if len(note) > 24:
                self.assertNotIn(note[:24], joined, item["id"])

    def test_authorized_fake_run_grades_after_generation_and_records_answers(self):
        calls = {"n": 0}

        def fake_generate(messages: list[dict[str, str]]) -> str:
            calls["n"] += 1
            if "Self-check" in messages[-1]["content"]:
                return _VERDICT_NO
            if "Revision pass" in messages[-1]["content"]:
                return "Revised answer (D) $97"
            return "Wage $97, corresponds to option (B)."

        receipt = execute_given_input_accuracy_support_run(
            "arxiv2305.04091v3:A1.T17:e1",
            generate=fake_generate,
            env={_LEAD_AUTH_ENV: "authorized"},
        )
        self.assertEqual(receipt["mode"], "authorized_generate_injected")
        self.assertTrue(receipt["generate_called"])
        self.assertFalse(receipt["live_llama_started"])
        self.assertFalse(receipt["falsification_evidenced"])
        self.assertFalse(receipt["self_correction_evidenced"])
        self.assertTrue(receipt["no_gold_in_prompts"])
        self.assertGreaterEqual(calls["n"], 2)  # deterministic mismatch → self-check path
        self.assertFalse(receipt["accuracy_support"]["self_check_skipped"])
        self.assertEqual(receipt["answers"]["first_pass"], "Wage $97, corresponds to option (B).")
        self.assertIn("grading_after_generation", receipt)
        self.assertIn("pass", receipt["grading_after_generation"]["first_pass"])
        self.assertTrue(receipt["comparison_baseline"]["remeasure_s12_forbidden"])
        self.assertTrue(receipt["comparison_baseline"]["s12_gold_pass"])

    def test_strict_self_correction_is_promoted_only_for_independent_fail_to_pass(self):
        responses = iter(
            [
                "25%",
                (
                    "CRITIQUE[1] STEP=percentage chain; WHY=the remaining percentage was applied "
                    "to the whole class; IMPACT=wrong remainder\n"
                    "LOCAL_REPAIR: percentage chain\n"
                    "VERDICT: CONTRADICTION_FOUND\n"
                    "- CONTRADICTS: percentage chain"
                ),
                "60%",
            ]
        )

        def fake_generate(_messages):
            return next(responses)

        receipt = execute_given_input_accuracy_support_run(
            "arxiv2305.04091v3:A1.T18:e2",
            generate=fake_generate,
            env={_LEAD_AUTH_ENV: "authorized"},
        )
        self.assertTrue(receipt["self_correction_evidenced"])
        self.assertTrue(receipt["accuracy_support"]["self_correction_evidenced"])
        self.assertTrue(receipt["accuracy_support"]["self_correction_evidence_basis"]["independent_final_pass"])

    def test_compound_plan_receives_explicit_context_and_cache_environment(self):
        def fake_generate(messages):
            if "Self-check" in messages[-1]["content"]:
                return _VERDICT_NO
            return "60%"

        receipt = execute_given_input_accuracy_support_run(
            "arxiv2305.04091v3:A1.T18:e2",
            generate=fake_generate,
            env={
                _LEAD_AUTH_ENV: "authorized",
                "MIMO_CONTEXT_WINDOW": "16384",
                "MIMO_PROMPT_CACHE": "off",
            },
        )
        plan = receipt["accuracy_support"]["compound_reasoning_support_plan"]
        self.assertEqual(plan["context_kv_linkage"]["context_limit_observed"], 16384)
        self.assertEqual(plan["context_kv_linkage"]["fit"], "unknown")
        self.assertFalse(plan["context_kv_linkage"]["cache_prompt_requested"])
        self.assertEqual(
            plan["checkpoint_continuation_linkage"]["checkpoint_decision"],
            "unobserved_pending_existing_policy",
        )


if __name__ == "__main__":
    unittest.main()
