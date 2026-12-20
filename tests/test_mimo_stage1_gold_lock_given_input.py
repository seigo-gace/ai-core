import unittest
from pathlib import Path

from runtime.mimo_stage1_gold_lock_given_input import (
    DEFAULT_GOLD_LOCK_PATH,
    DEFAULT_S12_RESULTS_DIR,
    PURPOSE_MARKER,
    UNRESOLVED_VERBATIM_HEADER,
    build_protected_compressible_split,
    build_s12_checkpoint_transcript,
    build_stage1_gold_lock_long_given_input_messages,
    compaction_ready_openai_messages,
    grade_continuation_against_gold,
    prepare_stage1_gold_local_compaction_with_continuation,
    strip_messages_for_openai_chat,
)


@unittest.skipUnless(
    DEFAULT_GOLD_LOCK_PATH.is_file() and DEFAULT_S12_RESULTS_DIR.is_dir(),
    "gold lock / S1-2 artifacts missing",
)
class Stage1GoldLockGivenInputTests(unittest.TestCase):
    def test_multiple_choice_grader_does_not_accept_symbolic_variable_as_answer(self):
        item = {
            "id": "synthetic-t17e2",
            "gold": {"type": "multiple_choice_letter", "value": "A", "display": "AB/2700"},
        }
        wrong = "The cost is A cents per bottle. None of the choices match."
        right = "Answer: (A) AB/2700."
        self.assertFalse(grade_continuation_against_gold(item, wrong)["pass"])
        self.assertTrue(grade_continuation_against_gold(item, right)["pass"])

    def test_builds_from_saved_s12_completions_not_synthetic_progress(self):
        messages, receipt = build_stage1_gold_lock_long_given_input_messages(answered_item_count=10)
        self.assertFalse(receipt["synthetic_progress_claims"])
        self.assertEqual(len(receipt["confirmed_fingerprints"]), 10)
        self.assertEqual(len(receipt["unresolved_item_ids"]), 6)
        self.assertEqual(receipt["verbatim_reference_repeats"], 0)
        tiers = [m.get("metadata", {}).get("tier") for m in messages if m.get("role") == "user"]
        self.assertEqual(tiers, ["compressible", "protected_core", "protected_unresolved_verbatim"])
        self.assertIn(UNRESOLVED_VERBATIM_HEADER, messages[-1]["content"])
        self.assertIn(PURPOSE_MARKER, messages[-2]["content"])

    def test_checkpoint_transcript_uses_s12_assistant_turns(self):
        messages, receipt = build_s12_checkpoint_transcript(answered_item_count=10)
        assistants = [m for m in messages if m.get("role") == "assistant"]
        self.assertEqual(len(assistants), 10)
        self.assertTrue(receipt["not_stage2_git_checkpoint"])

    def test_local_compaction_handoff_strict_budget_preserves_remaining_verbatim(self):
        messages, receipt = build_stage1_gold_lock_long_given_input_messages(answered_item_count=10)
        _, bundle = prepare_stage1_gold_local_compaction_with_continuation(
            messages,
            max_user_tokens=1170,
            receipt=receipt,
        )
        handoff = bundle["handoff"]
        self.assertTrue(handoff["meaning_retention_pass"], handoff)
        self.assertTrue(handoff["unresolved_verbatim_questions_retained"])
        self.assertEqual(handoff["unresolved_verbatim_questions_present"], 6)
        self.assertTrue(handoff["compressible_vault_dropped"])
        self.assertEqual(handoff["confirmed_s12_fact_count"], 10)
        self.assertEqual(handoff["locked_item_ids_present_after"], 16)

    def test_preserved_glue_budget_512_fails_meaning_retention(self):
        messages, receipt = build_stage1_gold_lock_long_given_input_messages(answered_item_count=10)
        _, bundle = prepare_stage1_gold_local_compaction_with_continuation(
            messages,
            max_user_tokens=512,
            receipt=receipt,
        )
        handoff = bundle["handoff"]
        self.assertFalse(handoff["meaning_retention_pass"])
        self.assertLess(handoff["confirmed_s12_fact_count"], 10)

    def test_strip_openai_metadata_removes_tier_metadata(self):
        messages, _ = build_protected_compressible_split(answered_item_count=10)
        stripped = strip_messages_for_openai_chat(messages)
        self.assertTrue(all("metadata" not in row for row in stripped))
        self.assertEqual(compaction_ready_openai_messages(messages), stripped)

    def test_wide_budget_may_retain_compressible_vault_without_char_reduction(self):
        messages, receipt = build_stage1_gold_lock_long_given_input_messages(answered_item_count=10)
        _, bundle = prepare_stage1_gold_local_compaction_with_continuation(
            messages,
            max_user_tokens=4096,
            receipt=receipt,
        )
        handoff = bundle["handoff"]
        self.assertTrue(handoff["meaning_retention_pass"])
        self.assertFalse(handoff["compressible_vault_dropped"])
        self.assertFalse(handoff["content_chars_reduced"])


if __name__ == "__main__":
    unittest.main()
