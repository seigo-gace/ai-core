import unittest
from pathlib import Path

from runtime.mimo_stage1_gold_lock_given_input import (
    COMPRESSIBLE_VAULT_MARKER,
    DEFAULT_GOLD_LOCK_PATH,
    DEFAULT_S12_RESULTS_DIR,
    UNRESOLVED_VERBATIM_HEADER,
    _unresolved_verbatim_snippets,
    build_native_generative_compact_input_messages,
    load_gold_lock,
    verify_native_compact_structural_handoff,
)


@unittest.skipUnless(
    DEFAULT_GOLD_LOCK_PATH.is_file() and DEFAULT_S12_RESULTS_DIR.is_dir(),
    "gold lock / S1-2 artifacts missing",
)
class Stage1GoldNativeCompactHandoffTests(unittest.TestCase):
    def test_native_input_puts_protected_first_user_not_compressible_vault(self):
        messages, receipt = build_native_generative_compact_input_messages(answered_item_count=10)
        self.assertTrue(receipt["first_user_is_original_issue_anchor_source"])
        self.assertTrue(receipt["metadata_stripped_for_http"])
        users = [m for m in messages if m.get("role") == "user"]
        self.assertEqual(len(users), 2)
        self.assertIn(UNRESOLVED_VERBATIM_HEADER, users[0]["content"])
        self.assertIn("confirmed S1-2 answer fingerprint", users[0]["content"])
        self.assertNotIn("confirmed S1-2 answer:\n", users[0]["content"])
        self.assertTrue(receipt["anchor_retention_strategy"].startswith("bounded_"))
        self.assertFalse(receipt["confirmed_answer_full_text_in_anchor"])
        self.assertIn(str(DEFAULT_S12_RESULTS_DIR), users[0]["content"])
        self.assertIn(COMPRESSIBLE_VAULT_MARKER, users[1]["content"])
        self.assertNotIn("metadata", users[0])

    def test_fake_native_do_compact_retains_unresolved_in_anchor(self):
        from mimoagent.agents.mimocode import MimocodeAgent
        from mimoagent.environments.local import LocalEnvironment
        import tempfile

        messages, shape = build_native_generative_compact_input_messages(answered_item_count=10)
        gold_lock = load_gold_lock()
        unresolved_ids = shape["unresolved_item_ids"]
        verbatim = _unresolved_verbatim_snippets(gold_lock, unresolved_ids)

        class _FakeModel:
            def query(self, msgs, **kwargs):
                self.last_kwargs = kwargs
                self.last_messages = msgs
                assert all("metadata" not in m for m in msgs if isinstance(m, dict))
                return {"content": "<summary>Model-compressed reasoning vault only.</summary>"}

        model = _FakeModel()
        work = Path(tempfile.mkdtemp())
        env = LocalEnvironment(cwd=str(work), timeout=10)
        env.start()
        agent = MimocodeAgent(
            model=model, env=env, tools=[], show_context_usage=False, msg_path=None, step_limit=0,
        )
        agent.messages = [dict(m) for m in messages]
        agent._do_compact()
        _, checkpoint = __import__(
            "runtime.mimo_stage1_gold_lock_given_input",
            fromlist=["build_s12_checkpoint_transcript"],
        ).build_s12_checkpoint_transcript(answered_item_count=10)
        handoff = verify_native_compact_structural_handoff(
            agent.messages,
            item_ids=shape["item_ids"],
            confirmed_fingerprints=checkpoint["confirmed_fingerprints"],
            unresolved_item_ids=unresolved_ids,
            unresolved_verbatim_snippets=verbatim,
        )
        self.assertTrue(handoff["native_original_user_issue_anchor_present"], handoff)
        self.assertEqual(handoff["unresolved_verbatim_in_compacted_history"], 6)
        self.assertTrue(handoff["native_structural_handoff_pass"], handoff)
        joined = "\n".join(str(m.get("content") or "") for m in model.last_messages)
        self.assertNotIn("metadata", joined)


if __name__ == "__main__":
    unittest.main()
