"""A-group pure Gate support and existing canonical checklist regression."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

from runtime.mimo_given_input_difficulty import plan_given_input_thinking_budget
from runtime.mimo_reasoning_support import (
    MAX_QUESTION_CHARS,
    audit_independent_cove,
    audit_reasoning_support,
    independent_cove_prompt,
    plan_reasoning_support,
)
from runtime.mimo_stage1_given_input_accuracy_support import (
    build_self_check_messages,
    classify_constraint_verification_states,
    parse_self_check_diagnostics,
    parse_self_check_verdict,
    parse_independent_cove_status,
    cove_independent_answer_disagrees,
)

QUESTION = "How many items are left? Take the last letters of each words in \"Lino Mariel\" and concatenate them."


def checklist(prompt):
    return prompt.split("EXPLICIT CONSTRAINT CHECKLIST (from the question text only):\n", 1)[1].split(
        "\nQUESTION-VISIBLE AUDIT OBSERVATIONS:", 1
    )[0]


class ReasoningSupportTests(unittest.TestCase):
    def test_gate_import_is_stdlib_only_under_both_entrypoints(self):
        runtime_dir = Path(__file__).resolve().parents[1] / "runtime"
        root = runtime_dir.parent
        for module, cwd in (("runtime.mimo_reasoning_support", root), ("mimo_reasoning_support", runtime_dir)):
            result = subprocess.run(
                [sys.executable, "-S", "-c", (
                    f"from {module} import plan_reasoning_support; import sys; "
                    "assert plan_reasoning_support('How many remain?', 256)['analysis_status']=='ANALYZED'; "
                    "assert not any('gold_lock' in x or x.endswith('mimo_harness') or x=='filelock' for x in sys.modules)"
                )], cwd=cwd, capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_plan_uses_existing_bounded_budget_and_no_text_in_receipt(self):
        private_question = QUESTION + " Identifier UNIQUE_TOKEN_ONLY."
        plan = plan_reasoning_support(private_question, 1024, wire_enabled=True)
        self.assertEqual(plan["thinking_budget_plan"], plan_given_input_thinking_budget(
            question_text=private_question, completion_max_tokens=1024, wire_enabled=True
        ))
        self.assertEqual(plan["constraint_count"], 2)
        self.assertEqual(plan["analysis_status"], "ANALYZED")
        self.assertLessEqual(
            plan["thinking_budget_plan"]["thinking_token_ceiling_estimate"],
            1024 - plan["thinking_budget_plan"]["answer_token_reserve"],
        )
        self.assertFalse(plan["semantic_verified"])
        self.assertFalse(plan["budget_application_claimed"])
        self.assertNotIn("UNIQUE_TOKEN_ONLY", json.dumps(plan))
        self.assertNotIn("Lino Mariel", json.dumps(plan))

    def test_unavailable_scope_declines_autoplan_without_input_manipulation(self):
        for question, max_tokens, status in [
            ("", 256, "NOT_EVALUATED_EMPTY_INPUT"),
            ("x" * (MAX_QUESTION_CHARS + 1), 256, "NOT_EVALUATED_INPUT_LIMIT"),
            ("first " * 1000, 256, "NOT_EVALUATED_INPUT_LIMIT"),
            ("What is two plus two?", 1, "NOT_EVALUATED_OUTPUT_LIMIT"),
        ]:
            plan = plan_reasoning_support(question, max_tokens)
            self.assertEqual(plan["analysis_status"], status)
            self.assertIsNone(plan["thinking_budget_plan"])
            self.assertFalse(plan["semantic_verified"])
        for bad in (0, -1, True, "256"):
            with self.assertRaises(ValueError):
                plan_reasoning_support("Question", bad)

    def test_audit_has_bounded_safe_findings_and_never_formal_acceptance(self):
        question = "First use 20% of your items then 25% of the remaining. What is the percentage left?"
        wrong = audit_reasoning_support(question, "70%")
        self.assertEqual(wrong["audit_status"], "CANDIDATE_ISSUES")
        self.assertIn("percentage_chain_value_mismatch", wrong["issue_codes"])
        clean = audit_reasoning_support(question, "60%")
        self.assertEqual(clean["audit_status"], "NO_CANDIDATE_ISSUES_NOT_VERIFIED")
        self.assertFalse(clean["semantic_verified"])
        self.assertFalse(clean["model_self_correction_verified"])
        self.assertFalse(clean["formal_acceptance_claimed"])
        free = audit_reasoning_support("Explain architecture in Japanese", "private-answer-marker")
        self.assertFalse(free["semantic_verified"])
        self.assertEqual(free["verified_parts_eligible_for_budget_reduction"], 0)
        self.assertNotIn("private-answer-marker", json.dumps(free))
        self.assertEqual(audit_reasoning_support(question, "a" * 40000)["analysis_status"],
                         "NOT_EVALUATED_ANSWER_LIMIT")

    def test_independent_cove_is_no_draft_prompt_and_metadata_only(self):
        question = "What is the percentage left?"
        prompt = independent_cove_prompt(question)
        self.assertIn(question, prompt[-1]["content"])
        self.assertNotIn("first-draft-secret", json.dumps(prompt))
        report = audit_independent_cove(
            question, "60%", "INDEPENDENT_ANSWER: 70%\nINDEPENDENT_STATUS: PASS"
        )
        self.assertEqual(report["comparison_status"], "DISAGREEMENT_SIGNAL")
        self.assertEqual(report["model_reported_status"], "PASS")
        self.assertFalse(report["semantic_verified"])
        self.assertFalse(report["independent_dispatch_verified"])
        self.assertNotIn("70%", json.dumps(report))
        agree = audit_independent_cove(
            question, "60%", "INDEPENDENT_ANSWER: 60%\nINDEPENDENT_STATUS: PASS"
        )
        self.assertEqual(agree["comparison_status"], "NO_DISAGREEMENT_SIGNAL_NOT_VERIFIED")
        for malformed in (
            "INDEPENDENT_ANSWER: 60%\nINDEPENDENT_STATUS: PASS\nINDEPENDENT_STATUS: FAIL",
            "INDEPENDENT_STATUS: PASS",
            "INDEPENDENT_ANSWER: 60%\nreasoning\nINDEPENDENT_STATUS: PASS",
        ):
            self.assertEqual(
                audit_independent_cove(question, "60%", malformed)["comparison_status"],
                "NOT_EVALUATED_MALFORMED",
            )

    def test_existing_self_check_does_not_promote_ambiguous_or_embedded_records(self):
        self.assertFalse(parse_self_check_diagnostics("LOCAL_REPAIR: NONE")["local_repair_requested"])
        self.assertFalse(parse_self_check_diagnostics("LOCAL_REPAIR:    NONE")["local_repair_requested"])
        self.assertTrue(parse_self_check_diagnostics("LOCAL_REPAIR: calculation")["local_repair_requested"])
        duplicated = parse_self_check_diagnostics(
            "VERIFY_Q[1]: Q\nVERIFY_A[1]: A\nVERIFY_STATUS[1]=FAIL\nVERIFY_STATUS[1]=PASS"
        )
        self.assertEqual(duplicated["verification_question_count"], 0)
        self.assertEqual(duplicated["verification_malformed_count"], 1)
        self.assertTrue(parse_self_check_verdict("Do not assert VERDICT: NO_CONTRADICTION in prose")[0])
        self.assertTrue(parse_self_check_verdict("VERDICT: NO_CONTRADICTION\nVERDICT: NO_CONTRADICTION")[0])
        self.assertTrue(parse_self_check_verdict("VERDICT: NO_CONTRADICTION\nVERDICT: MALFORMED")[0])
        empty_duplicate = parse_self_check_diagnostics(
            "VERIFY_Q[1]: Q\nVERIFY_Q[1]: \nVERIFY_A[1]: A\nVERIFY_STATUS[1]=PASS"
        )
        self.assertEqual(empty_duplicate["verification_question_count"], 0)
        self.assertEqual(empty_duplicate["verification_malformed_count"], 1)
        conflicting = "INDEPENDENT_ANSWER: 70%\nINDEPENDENT_STATUS: PASS\nINDEPENDENT_STATUS: FAIL"
        self.assertEqual(parse_independent_cove_status(conflicting), "UNKNOWN")
        self.assertFalse(cove_independent_answer_disagrees("What is the percentage left?", "60%", conflicting))

    def test_existing_self_check_drops_only_canonical_verified_constraint(self):
        # Raw extractor emits two overlapping quantity spans before the
        # actually verified concatenation. Its raw index does NOT equal the
        # canonical index; old code drops the wrong item.
        states = classify_constraint_verification_states(QUESTION, "ol")
        self.assertEqual(states[1]["kind"], "last_letter_concatenation")
        self.assertTrue(states[1]["reasoning_reduction_eligible"])
        check = checklist(build_self_check_messages(QUESTION, "ol", constraint_states=states)[-1]["content"])
        self.assertIn("[quantity_or_aggregate] How many items are left", check)
        self.assertNotIn("[last_letter_concatenation]", check)

    def test_existing_self_check_rejects_stale_or_unbound_reduction_state(self):
        states = classify_constraint_verification_states(QUESTION, "ol")
        forged = [{**states[1], "kind": states[0]["kind"], "source_span": states[0]["source_span"]}]
        check = checklist(build_self_check_messages(QUESTION, "ol", constraint_states=forged)[-1]["content"])
        self.assertIn("[last_letter_concatenation]", check)
        self.assertIn("[quantity_or_aggregate] How many items are left", check)


if __name__ == "__main__":
    unittest.main()
