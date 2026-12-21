import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from runtime.mimo_stage1_gold_lock_given_input import (
    DEFAULT_GOLD_LOCK_PATH,
    DEFAULT_S12_RESULTS_DIR,
    STAGE1_GOLD_COMPARISON_CONTINUATION_USER,
    build_stage1_gold_lock_long_given_input_messages,
    compaction_ready_openai_messages,
    load_gold_lock,
)
from runtime.mimo_stage1_given_input_checkpoint_policy import (
    apply_stage1_given_input_checkpoint_policy,
    decide_compaction,
    default_checkpoint_snapshot_path,
    grading_gold_absent_from_messages,
    max_input_tokens_for_context,
    native_tokenizer_input_measurement,
    stage1_checkpoint_policy_rules,
)

ROOT = Path(__file__).resolve().parents[1]
GLUE_EXPECTED = "fffa347df217bc99fc91a2999c66467e4fc006a3a4415dc7f7b3248e588a5efc"
BASELINE_013700Z_CONTINUATION = (
    ROOT
    / "evidence/stage1_s12_gold_compaction_comparison_20261219T013700Z"
    / "arm_a_uncompressed_baseline/continuation_request.json"
)


class Stage1CheckpointPolicyUnitTests(unittest.TestCase):
    def test_decide_skips_when_within_budget(self):
        self.assertEqual(
            decide_compaction(estimated_input_tokens=3125, max_input_tokens=14336),
            "skip_uncompressed",
        )
        self.assertEqual(
            decide_compaction(estimated_input_tokens=20_000, max_input_tokens=14336),
            "compact_backend_unselected",
        )
        self.assertEqual(
            decide_compaction(
                estimated_input_tokens=100,
                max_input_tokens=14336,
                request_compact=True,
                compact_backend="local",
            ),
            "compact_local",
        )

    def test_glue_sha256_unchanged(self):
        glue_path = ROOT / "runtime" / "mimo_stage1_given_input_continuation.py"
        digest = hashlib.sha256(glue_path.read_bytes()).hexdigest()
        self.assertEqual(digest, GLUE_EXPECTED)

    def test_policy_rules_forbid_repair_and_tool_loop(self):
        rules = stage1_checkpoint_policy_rules()
        self.assertFalse(rules["stage1_complete"])
        self.assertIn("repair_prompt", rules["compaction"]["forbidden"])
        self.assertTrue(rules["checkpoint"]["always_persist"])

    def test_native_tokenizer_measurement_reuses_existing_input_tokens_contract(self):
        calls = []

        def fake_post(url, payload, timeout):
            calls.append((url, payload, timeout))
            return {"input_tokens": 1500}

        measure = native_tokenizer_input_measurement(
            base_url="http://127.0.0.1:18420",
            model_name="bench",
            http_post_fn=fake_post,
        )
        measured = measure([{"role": "user", "content": "hello"}])
        self.assertEqual(measured, 1500)
        self.assertEqual(calls[0][0], "http://127.0.0.1:18420/v1/chat/completions/input_tokens")
        self.assertEqual(calls[0][1]["model"], "bench")
        self.assertEqual(calls[0][1]["max_tokens"], 1024)

    def test_native_measurement_overrides_estimate_for_capacity_decision(self):
        with tempfile.TemporaryDirectory() as tmp:
            measured = iter([15_000, 10_000])
            _projected, receipt = apply_stage1_given_input_checkpoint_policy(
                answered_item_count=10,
                checkpoint_path=Path(tmp) / "checkpoint.json",
                estimate_input_tokens=lambda _messages: 10,
                native_input_token_measure=lambda _messages: next(measured),
                context_window=16_384,
                continuation_max_tokens=1024,
                compaction_buffer=1024,
                compact_backend="local",
            )
        self.assertEqual(receipt["measured_input_tokens"], 15_000)
        self.assertEqual(receipt["input_token_measurement_source"], "native_tokenizer_endpoint")
        self.assertEqual(receipt["decision"], "compact_local")
        self.assertFalse(receipt["capacity_judgement"]["answer_reserve_satisfied"])


@unittest.skipUnless(
    DEFAULT_GOLD_LOCK_PATH.is_file() and DEFAULT_S12_RESULTS_DIR.is_dir(),
    "gold lock / S1-2 artifacts missing",
)
class Stage1CheckpointPolicyGoldTests(unittest.TestCase):
    def test_gold_corpus_skips_compaction_by_default(self):
        messages, _build_receipt = build_stage1_gold_lock_long_given_input_messages(answered_item_count=10)
        tail = STAGE1_GOLD_COMPARISON_CONTINUATION_USER
        # Evidence baseline: 013700Z arm_a measured ~3125 input tokens on live server; policy must skip compact.
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint_path = Path(tmp) / "checkpoint.json"
            projected, receipt = apply_stage1_given_input_checkpoint_policy(
                answered_item_count=10,
                checkpoint_path=checkpoint_path,
            )
            snap = json.loads(checkpoint_path.read_text())
        self.assertEqual(receipt["decision"], "skip_uncompressed")
        self.assertTrue(receipt["compaction_skipped"])
        self.assertFalse(receipt["compaction_applied"])
        self.assertEqual(receipt["stage1_path"], "gold_lock_uncompressed_plus_continuation")
        self.assertFalse(receipt["model_inference"])
        self.assertTrue(receipt["handoff"]["meaning_retention_pass"])
        self.assertTrue(receipt["grading_gold_check"]["grading_gold_absent"])
        self.assertEqual(projected[-1]["content"], tail)
        self.assertEqual(snap["receipt"]["protected_state"]["grading_gold_included"], False)
        self.assertEqual(len(snap["receipt"]["protected_state"]["unresolved_verbatim_blocks"]), 6)

    @unittest.skipUnless(BASELINE_013700Z_CONTINUATION.is_file(), "013700Z baseline evidence missing")
    def test_skip_messages_match_013700z_uncompressed_baseline_bytes(self):
        projected, receipt = apply_stage1_given_input_checkpoint_policy(
            answered_item_count=10,
            checkpoint_path=default_checkpoint_snapshot_path(answered_item_count=10),
        )
        self.assertEqual(receipt["decision"], "skip_uncompressed")
        baseline_messages = json.loads(BASELINE_013700Z_CONTINUATION.read_text(encoding="utf-8"))["messages"]
        projected_bytes = json.dumps(projected, ensure_ascii=False).encode("utf-8")
        baseline_bytes = json.dumps(baseline_messages, ensure_ascii=False).encode("utf-8")
        self.assertEqual(projected_bytes, baseline_bytes)

    def test_checkpoint_always_persisted_when_path_omitted(self):
        expected_path = default_checkpoint_snapshot_path(answered_item_count=10)
        _, receipt = apply_stage1_given_input_checkpoint_policy(answered_item_count=10)
        self.assertEqual(receipt["checkpoint_path"], str(expected_path))
        self.assertTrue(expected_path.is_file())
        self.assertIsNotNone(receipt["checkpoint_snapshot"])
        snap = json.loads(expected_path.read_text(encoding="utf-8"))
        self.assertFalse(snap["receipt"]["protected_state"]["grading_gold_included"])

    def test_explicit_compact_uses_fake_native_runner_without_inference(self):
        calls: list[list[dict]] = []

        def fake_native(msgs, **kwargs):
            calls.append(list(msgs))
            tail = kwargs.get("continuation_user") or STAGE1_GOLD_COMPARISON_CONTINUATION_USER
            compacted = [dict(m) for m in msgs]
            compacted.append({
                "role": "assistant",
                "content": "[compact summary]\n<summary>fake native summary retains protected anchor</summary>",
            })
            compacted.append({"role": "user", "content": tail})
            return compacted, {
                "stage1_path": "given_input_native_do_compact_plus_single_continuation_turn",
                "native_compaction": {"native_compact_applied": True},
            }

        projected, receipt = apply_stage1_given_input_checkpoint_policy(
            answered_item_count=10,
            request_compact=True,
            compact_backend="native",
            native_compact_runner=fake_native,
        )
        self.assertEqual(receipt["decision"], "compact_native")
        self.assertTrue(receipt["compaction_applied"])
        self.assertFalse(receipt["model_inference"])
        self.assertEqual(len(calls), 1)
        users = [m for m in calls[0] if m.get("role") == "user"]
        self.assertEqual(len(users), 2)
        self.assertTrue(receipt["grading_gold_check"]["grading_gold_absent"])
        self.assertEqual(projected[-1]["role"], "user")

    def test_forced_local_compact_preserves_unresolved_verbatim(self):
        measured_values = iter([15_000, 10_000])
        with tempfile.TemporaryDirectory() as tmp:
            projected, receipt = apply_stage1_given_input_checkpoint_policy(
                answered_item_count=10,
                request_compact=True,
                compact_backend="local",
                local_max_user_tokens=1170,
                native_input_token_measure=lambda _messages: next(measured_values),
                checkpoint_path=Path(tmp) / "checkpoint.json",
            )
        self.assertEqual(receipt["decision"], "compact_local")
        handoff = receipt["handoff"]
        self.assertTrue(handoff["meaning_retention_pass"])
        self.assertEqual(handoff["unresolved_verbatim_questions_present"], 6)
        self.assertEqual(receipt["post_compaction_input_tokens"], 10_000)
        self.assertEqual(
            receipt["post_compaction_measurement_source"],
            "native_tokenizer_endpoint",
        )
        self.assertTrue(receipt["post_compaction_capacity_judgement"]["measured"])
        self.assertTrue(receipt["post_compaction_capacity_judgement"]["answer_reserve_satisfied"])
        gold_lock = load_gold_lock()
        check = grading_gold_absent_from_messages(projected, gold_lock)
        self.assertTrue(check["grading_gold_absent"])

    def test_overflow_estimate_triggers_local_compact_without_request(self):
        def huge_estimate(_msgs):
            return max_input_tokens_for_context() + 1

        projected, receipt = apply_stage1_given_input_checkpoint_policy(
            answered_item_count=10,
            estimate_input_tokens=huge_estimate,
            compact_backend="local",
            local_max_user_tokens=4096,
        )
        self.assertEqual(receipt["decision"], "compact_local")
        self.assertTrue(receipt["compaction_applied"])
        self.assertTrue(receipt["handoff"]["meaning_retention_pass"])
        self.assertFalse(receipt["compaction_skipped"])
        self.assertIn("glue", receipt)

    def test_explicit_native_candidate_can_be_measured_without_local_quality_regression(self):
        calls: list[list[dict]] = []

        def fake_native(msgs, **kwargs):
            calls.append(list(msgs))
            tail = kwargs.get("continuation_user") or STAGE1_GOLD_COMPARISON_CONTINUATION_USER
            compacted = [dict(m) for m in msgs]
            compacted.append({"role": "assistant", "content": "[native summary]"})
            compacted.append({"role": "user", "content": tail})
            return compacted, {"stage1_path": "native", "native_compaction": {"native_compact_applied": True}}

        def huge_estimate(_msgs):
            return max_input_tokens_for_context() + 1

        with tempfile.TemporaryDirectory() as tmp:
            measured = iter([15_000, 10_000])
            _projected, receipt = apply_stage1_given_input_checkpoint_policy(
                answered_item_count=10,
                estimate_input_tokens=huge_estimate,
                native_compact_runner=fake_native,
                native_input_token_measure=lambda _messages: next(measured),
                compact_backend="native",
                checkpoint_path=Path(tmp) / "checkpoint.json",
            )
        self.assertEqual(receipt["compact_backend"], "native")
        self.assertEqual(receipt["decision"], "compact_native")
        self.assertEqual(len(calls), 1)
        self.assertEqual(receipt["post_compaction_input_tokens"], 10_000)
        self.assertTrue(receipt["post_compaction_capacity_judgement"]["answer_reserve_satisfied"])

    def test_native_compact_fails_closed_when_post_measurement_lacks_reserve(self):
        def fake_native(msgs, **kwargs):
            tail = kwargs.get("continuation_user") or STAGE1_GOLD_COMPARISON_CONTINUATION_USER
            compacted = [dict(m) for m in msgs]
            compacted.append({"role": "assistant", "content": "[native summary]"})
            compacted.append({"role": "user", "content": tail})
            return compacted, {"stage1_path": "native", "native_compaction": {"native_compact_applied": True}}

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "did not restore input"):
                apply_stage1_given_input_checkpoint_policy(
                    answered_item_count=10,
                    estimate_input_tokens=lambda _msgs: max_input_tokens_for_context() + 1,
                    native_input_token_measure=lambda _msgs: max_input_tokens_for_context() + 1,
                    compact_backend="native",
                    native_compact_runner=fake_native,
                    checkpoint_path=Path(tmp) / "checkpoint.json",
                )

    def test_overflow_without_selected_backend_fails_closed(self):
        def huge_estimate(_msgs):
            return max_input_tokens_for_context() + 1

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "explicitly selected compaction candidate"):
                apply_stage1_given_input_checkpoint_policy(
                    answered_item_count=10,
                    estimate_input_tokens=huge_estimate,
                    checkpoint_path=Path(tmp) / "checkpoint.json",
                )


if __name__ == "__main__":
    unittest.main()
