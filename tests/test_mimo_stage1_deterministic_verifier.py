import unittest

from runtime.mimo_stage1_deterministic_verifier import (
    verify_question_visible_action_constraints,
    verify_question_visible_numeric_constraints,
)


class DeterministicVerifierTests(unittest.TestCase):
    def test_detects_visible_percentage_chain_without_gold_or_task_id(self):
        question = (
            "A fund spends 20% of its budget, then 25% of the remaining budget. "
            "What percentage is left for the rest?"
        )
        findings = verify_question_visible_numeric_constraints(question, "56.25% remains.")
        self.assertEqual([item["code"] for item in findings], ["percentage_chain_value_mismatch"])
        self.assertNotIn("gold", findings[0]["basis"].casefold())

    def test_accepts_the_visible_chain_remainder(self):
        question = (
            "A fund spends 20% of its budget, then 25% of the remaining budget. "
            "What percentage is left for the rest?"
        )
        self.assertEqual(
            verify_question_visible_numeric_constraints(question, "60% remains."), []
        )

    def test_does_not_infer_a_percentage_chain_from_unrelated_percentages(self):
        question = "The survey reports 25% approval and 25% undecided. Explain the result."
        self.assertEqual(
            verify_question_visible_numeric_constraints(question, "50% is the total."), []
        )

    def test_declines_an_unsupported_three_stage_percentage_chain(self):
        question = (
            "Spend 20% first, then 25% of the remaining, then 50% of the remaining. "
            "What percentage is left for the rest?"
        )
        self.assertEqual(
            verify_question_visible_numeric_constraints(question, "30% remains."), []
        )

    def test_does_not_treat_total_spent_as_remaining_result(self):
        question = (
            "A fund spends 20% of its budget, then 25% of the remaining budget. "
            "What was the total amount spent?"
        )
        self.assertEqual(
            verify_question_visible_numeric_constraints(question, "40% was spent."), []
        )

    def test_generic_negated_action_detects_direct_claim(self):
        findings = verify_question_visible_action_constraints(
            "Walter does not flip the coin.",
            "Walter flipped the coin.",
        )
        self.assertEqual(findings[0]["status"], "CONTRADICTION")
        self.assertEqual(findings[0]["code"], "negated_action_contradiction")

    def test_generic_negated_action_does_not_flag_negated_or_plural_claim(self):
        question = "Walter does not flip the coin. Mikayla does not flip the coin."
        self.assertEqual(
            verify_question_visible_action_constraints(question, "No one flipped the coin."), []
        )
        self.assertEqual(
            verify_question_visible_action_constraints(question, "Walter did not flip the coin."), []
        )

    def test_conditional_action_is_unknown_not_contradiction(self):
        findings = verify_question_visible_action_constraints(
            "Walter does not flip the coin.",
            "If Walter flipped the coin, the state would change.",
        )
        self.assertEqual(findings[0]["status"], "UNKNOWN")

    def test_conditional_premise_is_not_treated_as_literal_prohibition(self):
        findings = verify_question_visible_action_constraints(
            "If Walter does not flip the coin, what happens next?",
            "Walter flipped the coin.",
        )
        self.assertEqual(findings[0]["status"], "UNKNOWN")

    def test_unrelated_negated_actor_does_not_hide_subject_contradiction(self):
        findings = verify_question_visible_action_constraints(
            "Walter does not flip the coin.",
            "Walter flipped the coin. Alice did not complain.",
        )
        self.assertEqual(findings[0]["status"], "CONTRADICTION")

    def test_collective_none_of_statement_is_not_affirmative_action(self):
        self.assertEqual(
            verify_question_visible_action_constraints(
                "Summer does not flip the coin.",
                "None of Summer, Lorena, or Shana flipped the coin.",
            ),
            [],
        )

    def test_contracted_negative_question_is_supported(self):
        findings = verify_question_visible_action_constraints(
            "Walter didn't flip the coin.",
            "Walter flipped the coin.",
        )
        self.assertEqual(findings[0]["status"], "CONTRADICTION")

    def test_same_action_with_different_object_is_unknown(self):
        findings = verify_question_visible_action_constraints(
            "Walter does not flip the coin.",
            "Walter flipped the card.",
        )
        self.assertEqual(findings[0]["status"], "UNKNOWN")
        self.assertEqual(findings[0]["code"], "object_scope_unsupported")

    def test_same_subject_and_action_without_object_is_not_contradiction(self):
        findings = verify_question_visible_action_constraints(
            "Walter does not flip the coin.",
            "Walter flipped something.",
        )
        self.assertEqual(findings[0]["status"], "UNKNOWN")


if __name__ == "__main__":
    unittest.main()
