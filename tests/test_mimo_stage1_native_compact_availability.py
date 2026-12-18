import tempfile
import unittest
from pathlib import Path

from runtime.mimo_stage1_given_input_continuation import native_generative_compact_availability


class Stage1NativeCompactAvailabilityTests(unittest.TestCase):
    def test_native_compact_availability_is_standalone_without_tool_loop(self):
        facts = native_generative_compact_availability()
        self.assertTrue(facts["standalone_do_compact_without_query_loop"])
        self.assertFalse(facts["tool_execution_required_for_do_compact"])
        self.assertFalse(facts["full_harness_tool_turn_loop_required"])
        self.assertFalse(facts["blocked"])

    def test_run_native_do_compact_records_capture_without_tools(self):
        class _FakeModel:
            def query(self, messages, **kwargs):
                return {"content": "<summary>anchor task retained\npending: verify tests</summary>"}

        from mimoagent.agents.mimocode import MimocodeAgent
        from mimoagent.environments.local import LocalEnvironment

        work = Path(tempfile.mkdtemp())
        env = LocalEnvironment(cwd=str(work), timeout=10)
        env.start()
        agent = MimocodeAgent(
            model=_FakeModel(), env=env, tools=[], show_context_usage=False, msg_path=None, step_limit=0,
        )
        agent.messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "do task"},
            {"role": "assistant", "content": "working"},
        ]
        agent._do_compact()
        self.assertGreater(agent._compact_count, 0)
        self.assertFalse(any(message.get("role") == "tool" for message in agent.messages))


if __name__ == "__main__":
    unittest.main()