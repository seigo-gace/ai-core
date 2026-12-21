import unittest

from runtime.mimo_stage1_verification_method_survey import (
    survey_verification_reuse_assets,
    two_pass_gating_policy,
)


class VerificationMethodSurveyTests(unittest.TestCase):
    def test_local_two_pass_labeled_infrastructure_not_capability_adopted(self):
        receipt = survey_verification_reuse_assets()
        by_name = {r["name"]: r for r in receipt["local_assets"]}
        self.assertEqual(
            by_name["mimo_stage1_given_input_accuracy_support bounded two-pass"]["reuse_decision"],
            "WIRED_INFRASTRUCTURE",
        )

    def test_gating_matches_deterministic_skip_not_verdict_and(self):
        policy = two_pass_gating_policy()
        self.assertEqual(policy["schema"], "ai-core.mimo-stage1-verification-method-survey/v1.two-pass-gating/v4")
        self.assertEqual(len(policy["skip_self_check_generate_when"]), 2)
        self.assertFalse(policy["self_check_generate_always_after_first_answer"])
        self.assertTrue(policy["first_pass_thinking_not_observable_fail_closed"])

    def test_self_refine_and_cove_are_adapted_not_frameworks(self):
        receipt = survey_verification_reuse_assets()
        by_name = {r["name"]: r for r in receipt["public_originals"]}
        self.assertEqual(
            by_name["Self-Refine (paper + reference implementation)"]["reuse_decision"],
            "ADAPT_IDEA_ONLY",
        )
        self.assertEqual(by_name["Self-Refine (paper + reference implementation)"]["license"], "Apache-2.0")
        self.assertEqual(
            by_name["Chain-of-Verification (CoVe paper)"]["reuse_decision"],
            "ADAPT_IDEA_ONLY",
        )
        self.assertEqual(
            by_name["Self-Refine (paper + reference implementation)"]["implementation_status"],
            "IMPLEMENTED_MINIMAL_ADAPTATION",
        )
        self.assertEqual(
            by_name["Chain-of-Verification (CoVe paper)"]["implementation_status"],
            "IMPLEMENTED_MINIMAL_ADAPTATION",
        )
        self.assertEqual(by_name["ritun16/chain-of-verification (community LangChain)"]["reuse_decision"], "REJECT_FRAMEWORK")

    def test_two_pass_gating_skips_without_confidence_only(self):
        policy = two_pass_gating_policy()
        self.assertTrue(policy["model_self_reported_confidence_not_sole_gate"])
        self.assertTrue(policy["per_item_audit_rules_not_primary_improvement_path"])
        self.assertFalse(policy["falsification_evidenced"])
        self.assertTrue(policy["deterministic_issues_merged_with_self_check_issues"])

    def test_survey_records_no_live_connection(self):
        receipt = survey_verification_reuse_assets()
        self.assertFalse(receipt["live_inference_connected"])
        self.assertFalse(receipt["host_clone_self_refine"])


if __name__ == "__main__":
    unittest.main()
