import unittest

from runtime.mimo_stage1_deterministic_verifier import (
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

    def test_does_not_treat_total_spent_as_remaining_result(self):
        question = (
            "A fund spends 20% of its budget, then 25% of the remaining budget. "
            "What was the total amount spent?"
        )
        self.assertEqual(
            verify_question_visible_numeric_constraints(question, "40% was spent."), []
        )


if __name__ == "__main__":
    unittest.main()
