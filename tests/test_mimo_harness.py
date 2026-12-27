import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
import os
from unittest.mock import patch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.mimo_harness import (_mimoagent_compaction_slice, HarnessError, _agent_query_kwargs, _collect_candidate, _context_window, _execution_identity, _failure_class, _is_compaction_retryable, _mimocode_tool_specs, _mimocode_capability_system_template, _completion_fence_needed, _stable_candidate_nudge_needed, _mimocode_local_compaction_projection, _model_request_timeout,
                                 _prepare_workspace, _request_kwargs, build_receipt,
                                 preflight_budget, _safe_messages, _snapshot_candidate_checkpoint)
from runtime.mimo_harness import _next_adaptive_step_limit
from runtime.mimo_harness import _adaptive_compaction_threshold
from runtime.mimo_harness import _adaptive_compaction_input_threshold
from runtime.mimo_harness import _adaptive_effort_plan
from runtime.mimo_harness import _next_adaptive_output_budget
from runtime.mimo_harness import _adaptive_failure_output_budget
from runtime.mimo_harness import _call_unwrapped_query
from runtime.mimo_harness import _tool_outcome_succeeded
from runtime.mimo_harness import _mimocode_runtime_tool_names
from runtime.mimo_harness import _safe_validation_command, _select_post_edit_validation_command, _with_post_edit_validation
from runtime.mimo_harness import (
    _post_edit_validation_event_from_outcome,
    _resume_baseline_validation_message,
    _resume_baseline_validation_needed,
)


class FakeResponse:
    def __init__(self, value):
        self.value = value
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False
    def read(self):
        return json.dumps(self.value).encode()
    def __iter__(self):
        return iter(())


def fake_json_load(response):
    return response.value


class MimoHarnessTests(unittest.TestCase):
    def test_model_request_timeout_leaves_existing_termination_headroom(self):
        self.assertEqual(_model_request_timeout(3600), 3600)
        self.assertEqual(_model_request_timeout(3600, outer_timeout=420, termination_grace=20), 399)
        self.assertEqual(_model_request_timeout(420, outer_timeout=420, termination_grace=20), 399)
        with self.assertRaises(ValueError):
            _model_request_timeout(0)
        with self.assertRaises(ValueError):
            _model_request_timeout(100, outer_timeout=0)

    def test_aider_style_validation_command_is_bounded(self):
        self.assertEqual(_safe_validation_command("npm test"), "npm test")
        self.assertEqual(_safe_validation_command("npm run test:unit"), "npm run test:unit")
        self.assertEqual(_safe_validation_command("pytest tests/test_unit.py"), "pytest tests/test_unit.py")
        self.assertEqual(_safe_validation_command("python3 -m pytest"), "python3 -m pytest")
        self.assertEqual(_safe_validation_command("node --test test/unit.cjs"), "node --test test/unit.cjs")
        self.assertIsNone(_safe_validation_command("npm test; cat /secret"))
        self.assertIsNone(_safe_validation_command("./run-all-tests.sh"))

    def test_aider_style_validation_uses_declared_package_test_only_for_verification_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            (workspace / "package.json").write_text(
                json.dumps({"scripts": {"test": "node test.js", "build": "node build.js"}}),
                encoding="utf-8",
            )
            self.assertIsNone(_select_post_edit_validation_command(workspace, "Inspect the repository"))
            self.assertEqual(
                _select_post_edit_validation_command(workspace, "Implement the fix and run tests"),
                "npm test",
            )
            self.assertEqual(
                _select_post_edit_validation_command(
                    workspace, "Implement the fix and run `node --test test/priority.test.cjs`"
                ),
                "node --test test/priority.test.cjs",
            )
            self.assertIsNone(
                _select_post_edit_validation_command(workspace, "Implement the fix and run `npm run test:unit`")
            )
            (workspace / "package.json").write_text(
                json.dumps({"scripts": {"test": "node test.js", "test:unit": "node unit.js"}}),
                encoding="utf-8",
            )
            self.assertEqual(
                _select_post_edit_validation_command(workspace, "Implement the fix and run `npm run test:unit`"),
                "npm run test:unit",
            )
            self.assertIsNone(
                _select_post_edit_validation_command(workspace, "Implement the fix and run focused tests")
            )
            self.assertEqual(
                _select_post_edit_validation_command(
                    workspace,
                    "Implement the fix, add focused regression coverage, and run the repository test",
                ),
                "npm test",
            )
            self.assertEqual(
                _select_post_edit_validation_command(
                    workspace,
                    "Implement the fix with focused regression and run the repo test",
                ),
                "npm test",
            )

    def test_aider_style_validation_preserves_edit_observation_and_returns_failure(self):
        result = _with_post_edit_validation(
            {"output": "Edit applied successfully.", "success": True, "metadata": {"diff": "diff"}},
            {"output": "AssertionError: expected 1, got 0", "success": False,
             "metadata": {"cwd": "/workspace", "returncode": 1, "duration": 2}},
            "npm test",
        )
        self.assertFalse(result.success)
        self.assertIn("Edit applied successfully.", result.output)
        self.assertIn("AssertionError", result.output)
        self.assertEqual(result.metadata["post_edit_validation"]["status"], "FAIL")
        self.assertEqual(result.metadata["returncode"], 1)

    def test_resume_baseline_validation_only_when_resume_and_command_exist(self):
        self.assertFalse(_resume_baseline_validation_needed(None, "npm test"))
        self.assertFalse(_resume_baseline_validation_needed({}, None))
        self.assertFalse(_resume_baseline_validation_needed(None, None))
        self.assertTrue(
            _resume_baseline_validation_needed(
                {"schema": "ai-core.mimo-resume/v1", "patch_sha256": "a" * 64},
                "npm test",
            )
        )

    def test_resume_baseline_validation_message_uses_bounded_post_edit_feedback(self):
        raw = "AssertionError: expected p30, received p50\n" + ("x" * 20_000)
        message = _resume_baseline_validation_message(
            {"output": raw, "success": False,
             "metadata": {"cwd": "/workspace", "returncode": 1, "duration": 3}},
            "npm test",
        )
        self.assertIn("Resume baseline", message)
        self.assertIn("[AIDER_AUTO_TEST] npm test: FAIL", message)
        self.assertIn("AssertionError", message)
        event = _post_edit_validation_event_from_outcome(
            {"output": raw, "success": False, "metadata": {"returncode": 1, "duration": 3}},
            "npm test",
            reason="resume_baseline",
            step=0,
        )
        self.assertEqual(event["reason"], "resume_baseline")
        self.assertEqual(event["status"], "FAIL")
        self.assertEqual(event["returncode"], 1)

    def test_aider_style_validation_bounds_failure_feedback_but_keeps_digest(self):
        raw = "first failure line\n" + ("x" * 20_000) + "\nlast failure line"
        result = _with_post_edit_validation(
            {"output": "Edit applied successfully.", "success": True},
            {"output": raw, "success": False,
             "metadata": {"cwd": "/workspace", "returncode": 1, "duration": 2}},
            "npm test",
        )
        event = result.metadata["post_edit_validation"]
        self.assertTrue(event["feedback_truncated"])
        self.assertLess(event["feedback_bytes"], event["output_bytes"])
        self.assertLessEqual(event["feedback_bytes"], 8192)
        self.assertEqual(
            event["output_sha256"],
            hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        )
        self.assertIn("first failure line", result.output)
        self.assertIn("last failure line", result.output)

    def test_public_mimoagent_compaction_surgery_is_used_for_existing_boundaries(self):
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "old request"},
            {"role": "user", "content": "[compact boundary]\ncompact_count: 1"},
            {"role": "user", "content": "[compact summary]\nsummary"},
            {"role": "assistant", "content": "latest"},
        ]
        compacted, receipt = _mimoagent_compaction_slice(messages)
        self.assertEqual(receipt["status"], "USED")
        self.assertEqual(receipt["asset"], "mimoagent.compaction.surgery")
        self.assertEqual([row["content"] for row in compacted], ["system", "[compact summary]\nsummary", "latest"])

    def test_adaptive_step_limit_grows_only_within_bound(self):
        self.assertEqual(_next_adaptive_step_limit(6, 32), 9)
        self.assertEqual(_next_adaptive_step_limit(9, 32), 13)
        self.assertEqual(_next_adaptive_step_limit(30, 32), 32)

        with self.assertRaises(ValueError):
            _next_adaptive_step_limit(0, 32)
        with self.assertRaises(ValueError):
            _next_adaptive_step_limit(8, 7)

    def test_adaptive_effort_plan_scales_initial_budget_from_task_shape(self):
        plan = _adaptive_effort_plan(
            "Implement and debug a multi-file repository change, then run tests and verify the regression.",
            8, 20, 768, 16384)
        self.assertEqual(plan["tier"], 2)
        self.assertEqual(plan["initial_step_limit"], 12)
        self.assertEqual(plan["initial_max_tokens"], 1152)
        self.assertEqual(_adaptive_effort_plan("Explain this function", 8, 20, 768, 16384)["tier"], 0)

    def test_runtime_tool_selection_defers_large_task_schema_until_delegation(self):
        extra = ("skill_search", "skill_load", "repo_map", "read_budgeted", "lsp_lookup")
        ordinary = _mimocode_runtime_tool_names("Fix the parser and run its tests", extra)
        delegated = _mimocode_runtime_tool_names("Delegate parallel work to an independent subagent", extra)
        japanese_delegated = _mimocode_runtime_tool_names("この作業を開発サブエージェントへ委任", extra)
        self.assertNotIn("task", ordinary)
        self.assertIn("task", delegated)
        self.assertIn("task", japanese_delegated)
        self.assertEqual(ordinary[:7], ("bash", "read", "write", "edit", "grep", "glob", "compact"))
        self.assertEqual(ordinary[-5:], extra)

    def test_adaptive_compaction_threshold_uses_window_and_buffer(self):
        self.assertEqual(_adaptive_compaction_threshold(16384, 0.90, 1024), 14745)
        self.assertEqual(_adaptive_compaction_threshold(16384, 0.99, 1024), 15360)
        with self.assertRaises(ValueError):
            _adaptive_compaction_threshold(1023, 0.90, 10)
        with self.assertRaises(ValueError):
            _adaptive_compaction_threshold(16384, 1.0, 1024)

    def test_dynamic_compaction_threshold_reserves_current_output_budget(self):
        self.assertEqual(_adaptive_compaction_input_threshold(16384, 1152, 1024), 14208)
        self.assertEqual(_adaptive_compaction_input_threshold(16384, 4096, 1024), 11264)
        with self.assertRaises(ValueError):
            _adaptive_compaction_input_threshold(16384, 0, 1024)

    def test_capability_guidance_advertises_registered_tools_without_loading_bodies(self):
        template = _mimocode_capability_system_template(
            "base {{cwd}}",
            ("skill_search", "skill_load", "repo_map", "read_budgeted", "lsp_lookup"),
            [{"name": "systematic-debugging", "description": "Find the root cause."}],
        )
        self.assertIn("base {{cwd}}", template)
        self.assertIn("skill_search", template)
        self.assertIn("read_budgeted", template)
        self.assertIn("systematic-debugging", template)
        self.assertIn("bodies remain on demand", template)
        self.assertNotIn("NO FIXES WITHOUT ROOT CAUSE", template)
        self.assertIn("READ_CONTINUATION", template)

    def test_public_budgeted_read_is_registered_in_native_tool_registry(self):
        from runtime.mimo_harness import _register_capability_tools
        from mimoagent.tools import mimocode as mimo_tools
        names = _register_capability_tools()
        self.assertIn("read_budgeted", names)
        tool = mimo_tools.MIMOCODE_TOOL_CLASSES["read_budgeted"]({})
        schema = tool.get_function_parameters()
        self.assertEqual(schema["required"], ["file_path", "budget_tokens"])
        from runtime.mimo_public_context import MAX_BUDGET_TOKENS
        self.assertEqual(schema["properties"]["budget_tokens"]["maximum"], MAX_BUDGET_TOKENS)
        self.assertEqual(MAX_BUDGET_TOKENS, 2048)

    def test_completion_fence_only_covers_successful_pending_tool_turn(self):
        agent = type("Agent", (), {"messages": [
            {"role": "assistant", "tool_calls": [{"id": "call-1"}]},
            {"role": "tool", "tool_call_id": "call-1"},
        ]})()
        latest = {"successful_tools": 1, "failed_tools": 0}
        self.assertTrue(_completion_fence_needed(agent, latest, False))
        self.assertFalse(_completion_fence_needed(agent, latest, True))
        agent.messages.append({"role": "assistant", "content": "done"})
        self.assertFalse(_completion_fence_needed(agent, latest, False))

    def test_stable_candidate_nudge_requires_same_candidate_and_success(self):
        rows = [{"patch_sha256": "a" * 64}, {"patch_sha256": "a" * 64}]
        self.assertTrue(_stable_candidate_nudge_needed(rows, {"successful_tools": 1, "failed_tools": 0}, False))
        self.assertFalse(_stable_candidate_nudge_needed(rows, {"successful_tools": 0, "failed_tools": 0}, False))
        self.assertFalse(_stable_candidate_nudge_needed([{ "patch_sha256": "a" * 64 }, {"patch_sha256": "b" * 64}], {"successful_tools": 1, "failed_tools": 0}, False))
        self.assertFalse(_stable_candidate_nudge_needed(rows, {"successful_tools": 1, "failed_tools": 0}, True))
        baseline = "a" * 64
        self.assertFalse(
            _stable_candidate_nudge_needed(
                rows, {"successful_tools": 1, "failed_tools": 0}, False, baseline_patch_sha=baseline
            )
        )
        self.assertTrue(
            _stable_candidate_nudge_needed(
                rows, {"successful_tools": 1, "failed_tools": 0}, False, baseline_patch_sha="b" * 64
            )
        )

    def test_public_query_uses_unwrapped_once(self):
        with self.assertRaises(ValueError):
            _adaptive_compaction_threshold(16384, 0.90, -1)

    def test_failed_observation_budget_only_grows_for_new_executed_failure(self):
        self.assertEqual(_adaptive_failure_output_budget(768, 768, 16384, 1, 1), 1536)
        self.assertEqual(_adaptive_failure_output_budget(768, 768, 16384, 0, 1), 768)
        self.assertEqual(_adaptive_failure_output_budget(768, 768, 16384, 1, 0), 768)
        with self.assertRaises(ValueError):
            _adaptive_failure_output_budget(768, 768, 16384, -1, 1)
    def test_adaptive_output_budget_only_grows_with_valid_values(self):
        self.assertEqual(_next_adaptive_output_budget(768, 768, 16384), 1536)
        self.assertEqual(_next_adaptive_output_budget(1536, 768, 16384), 3072)
        self.assertEqual(_next_adaptive_output_budget(768, 768, 1024), 768)
        with self.assertRaises(ValueError):
            _next_adaptive_output_budget(0, 768, 16384)
        with self.assertRaises(ValueError):
            _next_adaptive_output_budget(768, 0, 16384)
        calls = []
        def implementation(instance, messages, **kwargs):
            calls.append((instance, messages, kwargs))
            return ("ok", {})
        def wrapper(*args, **kwargs):
            raise AssertionError("retry wrapper was called")
        wrapper.__wrapped__ = implementation
        class FakeModel:
            _query = wrapper
        instance = object()
        self.assertEqual(_call_unwrapped_query(FakeModel, instance, [], {"max_tokens": 1}), ("ok", {}))
    def test_tool_outcome_progress_rejects_failures(self):
        class Output:
            success = True

        class FailedOutput:
            success = False

        self.assertTrue(_tool_outcome_succeeded(Output()))
        self.assertFalse(_tool_outcome_succeeded(FailedOutput()))
        self.assertFalse(_tool_outcome_succeeded(RuntimeError("tool failed")))
        self.assertTrue(_tool_outcome_succeeded({"output": "ok"}))
        self.assertFalse(_tool_outcome_succeeded({"success": False, "output": "failed"}))
    def test_new_failed_execution_evidence_enables_correction_once(self):
        from runtime.mimo_harness import _new_tool_observation
        seen = set()
        call = {"id": "first", "function": {"name": "bash", "arguments": '{"command":"npm test"}'}}
        failed = {"success": False, "output": "AssertionError: expected 1, got 0",
                  "metadata": {"cwd": "/workspace", "returncode": 1, "duration": 1}}
        self.assertTrue(_new_tool_observation(call, failed, seen))
        call["id"] = "retry"
        failed["metadata"]["duration"] = 2
        self.assertFalse(_new_tool_observation(call, failed, seen))
        passed = {"success": True, "output": "tests passed", "metadata": {"cwd": "/workspace", "returncode": 0}}
        self.assertTrue(_new_tool_observation(call, passed, seen))
        self.assertFalse(_new_tool_observation(call, passed, seen))

    def test_new_observation_does_not_credit_blocked_or_format_failures(self):
        from runtime.mimo_harness import _new_tool_observation
        seen = set()
        call = {"function": {"name": "bash", "arguments": "{}"}}
        self.assertFalse(_new_tool_observation(call, RuntimeError("blocked"), seen))
        self.assertFalse(_new_tool_observation(call, {"output": "blocked", "metadata": {}}, seen))
        self.assertFalse(_new_tool_observation(call, {"output": "", "metadata": {"cwd": "/workspace"}}, seen))
        self.assertFalse(seen)

    def test_native_compaction_uses_non_stream_transport(self):
        is_compaction, measured, wire = _agent_query_kwargs(
            {"max_tokens": 2048, "stream": True, "temperature": 0.6}, {})
        self.assertTrue(is_compaction)
        self.assertFalse(measured["stream"])
        self.assertFalse(wire["stream"])
        _, _, normal_wire = _agent_query_kwargs(
            {"max_tokens": 2048, "stream": True}, {"tools": []})
        self.assertTrue(normal_wire["stream"])

    def test_native_compaction_admission_uses_actual_generation_budget(self):
        from runtime.mimo_harness import _preflight_and_wire_kwargs
        defaults = {"max_tokens": 2048, "api_key": "not-on-wire", "temperature": 0.6}
        measured, wire = _preflight_and_wire_kwargs(defaults, {})
        self.assertEqual(measured["max_tokens"], 2048)
        self.assertEqual(wire["max_tokens"], 2048)
        self.assertNotIn("api_key", measured)
        measured, wire = _preflight_and_wire_kwargs(defaults, {"max_tokens": 3072, "tools": []})
        self.assertEqual(measured["max_tokens"], wire["max_tokens"])
        self.assertEqual(wire["max_tokens"], 3072)
        self.assertEqual(wire["tools"], [])

    def test_context_pressure_pages_exact_read_observation_without_losing_task_or_failures(self):
        from runtime.mimo_harness import _page_read_observations
        from pathlib import Path
        import tempfile, hashlib, copy
        text = "<path>/workspace/src/a.js</path>\n<type>file</type>\n<content>\n" + "1: 日本語\n"*1600 + "</content>"
        messages = [{"role":"system","content":"system"},
                    {"role":"user","content":"original task"},
                    {"role":"assistant","content":None,"tool_calls":[{"id":"r","function":{"name":"read"}}]},
                    {"role":"tool","name":"read","tool_call_id":"r","content":text},
                    {"role":"tool","name":"bash","tool_call_id":"b","content":"AssertionError: failed"},
                    {"role":"tool","name":"read","tool_call_id":"f","content":"Error: file not readable" + "x"*5000}]
        original=copy.deepcopy(messages)
        with tempfile.TemporaryDirectory() as directory:
            options=list(_page_read_observations(messages,Path(directory)))
            self.assertEqual(len(options),1)
            projected, rows=options[0]
            self.assertEqual(messages,original)
            self.assertEqual(projected[:3],original[:3])
            self.assertEqual(projected[4:],original[4:])
            self.assertEqual(projected[3]["tool_call_id"],"r")
            self.assertEqual(Path(rows[0]["archive_path"]).read_bytes(),text.encode("utf-8"))
            self.assertEqual(rows[0]["sha256"],hashlib.sha256(text.encode("utf-8")).hexdigest())
            self.assertEqual(rows[0]["content"],text)
            self.assertLess(len(projected[3]["content"]),len(text))
            self.assertEqual(list(_page_read_observations(projected,Path(directory))),[])

    def test_model_decided_compaction_keeps_retrievable_read_index_and_failure(self):
        from runtime.mimo_harness import _compaction_read_projection, _archive_index_message
        from pathlib import Path
        import tempfile, json, hashlib
        messages=[{"role":"system","content":"system"},{"role":"user","content":"exact task"},
                  {"role":"tool","name":"bash","tool_call_id":"t","content":"test failed"},
                  {"role":"tool","name":"read","tool_call_id":"a","content":"<path>/workspace/a</path><type>file</type><content>"+"a"*6000+"</content>"},
                  {"role":"tool","name":"read","tool_call_id":"b","content":"<path>/workspace/b</path><type>file</type><content>"+"b"*5000+"</content>"},
                  {"role":"user","content":"native summary request"}]
        with tempfile.TemporaryDirectory() as value:
            root=Path(value)
            attempts=[]
            def admit(projected):
                attempts.append(projected)
                if sum(m.get("content","").startswith("[paged native read") for m in projected if isinstance(m.get("content"),str)) < 2:
                    raise HarnessError("MIMO_CONTEXT_BUDGET_EXCEEDED")
                return {"input_tokens":1000,"effective_max_tokens":2048}
            projected,rows,result=_compaction_read_projection(messages,root,admit)
            self.assertEqual(len(attempts),3)
            self.assertEqual(result["effective_max_tokens"],2048)
            self.assertEqual(len(rows),2)
            self.assertEqual(projected[:3],messages[:3])
            self.assertEqual(projected[-1],messages[-1])
            self.assertEqual([m["tool_call_id"] for m in projected[3:5]],["a","b"])
            anchor=_archive_index_message(rows+rows,root)
            data=next(root.glob("index-*.json")).read_bytes()
            self.assertIn(hashlib.sha256(data).hexdigest(),anchor)
            self.assertEqual(len(json.loads(data)),2)
            for row in json.loads(data):
                self.assertEqual(hashlib.sha256(Path(row["archive_path"]).read_bytes()).hexdigest(),row["sha256"])

    def test_compaction_projects_only_until_actual_admission(self):
        from runtime.mimo_harness import _compaction_read_projection
        messages=[{"role":"user","content":"original"},
                  {"role":"tool","name":"read","tool_call_id":"a","content":"<path>/workspace/a</path><type>file</type><content>"+"a"*6000+"</content>"},
                  {"role":"tool","name":"read","tool_call_id":"b","content":"<path>/workspace/b</path><type>file</type><content>"+"b"*5000+"</content>"}]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/"archive"
            same,rows,_=_compaction_read_projection(messages,root,lambda _: {"input_tokens":123})
            self.assertIs(same,messages); self.assertEqual(rows,[]); self.assertFalse(root.exists())
            calls=[]
            def admit(projected):
                calls.append(projected)
                if len(calls)==1:raise HarnessError("MIMO_CONTEXT_BUDGET_EXCEEDED")
                return {"input_tokens":456,"effective_max_tokens":2048}
            projected,rows,result=_compaction_read_projection(messages,root,admit)
            self.assertEqual(len(calls),2);self.assertEqual(len(rows),1)
            self.assertEqual(projected[2],messages[2]);self.assertEqual(projected[0],messages[0])
            self.assertEqual(projected[1]["tool_call_id"],"a")
            self.assertEqual(len(list(root.glob("*.txt"))),1)
            self.assertEqual(result["effective_max_tokens"],2048)

    def test_e01_historical_bash_and_medium_read_admit_without_compaction(self):
        from runtime.mimo_harness import _compaction_read_projection, _admission_details
        import hashlib, copy
        def round_(name, ident, body):
            return [{"role":"assistant","tool_calls":[{"id":ident,"function":{"name":name}}]},
                    {"role":"tool","name":name,"tool_call_id":ident,"content":body}]
        old_bash="[native bash observation; exit=0]\n"+"b"*4520
        old_read="<path>/workspace/test.cjs</path><type>file</type><content>"+"r"*1830+"</content>"
        messages=[{"role":"system","content":"system"},{"role":"user","content":"original task"},
                  *round_("bash","old-bash",old_bash),*round_("read","old-read",old_read),
                  *round_("bash","latest","AssertionError: current failure"),{"role":"user","content":"finish the original task"}]
        original=copy.deepcopy(messages)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"archive"; attempts=[]
            def admit(projected):
                attempts.append(projected)
                count=sum(m.get("content", "").startswith("[paged native ") for m in projected)
                if count<2:
                    raise HarnessError("MIMO_CONTEXT_BUDGET_EXCEEDED",{"input_tokens":14800-count*300,"effective_max_tokens":1552+count*300,"requested_max_tokens":2048,"context_tokens":16384})
                return {"input_tokens":14048,"effective_max_tokens":2048,"requested_max_tokens":2048}
            projected,rows,result=_compaction_read_projection(messages,root,admit)
            self.assertEqual(len(attempts),3);self.assertEqual(len(rows),2)
            self.assertEqual(result["effective_max_tokens"],2048)
            self.assertEqual(messages,original);self.assertEqual(projected[-3:],original[-3:])
            self.assertEqual([m.get("tool_call_id") for m in projected],[m.get("tool_call_id") for m in original])
            for row in rows:
                raw=Path(row["archive_path"]).read_bytes()
                self.assertEqual(raw,row["content"].encode());self.assertEqual(hashlib.sha256(raw).hexdigest(),row["sha256"])
            self.assertEqual(_admission_details(HarnessError("x",{"input_tokens":14800,"api_key":"secret"})),{"input_tokens":14800})

    def test_latest_large_read_is_last_resort_and_failed_bash_is_not_paged(self):
        from runtime.mimo_harness import _page_read_observations
        def rnd(name, ident, body):
            return [{"role":"assistant","tool_calls":[{"id":ident,"function":{"name":name}}]},
                    {"role":"tool","name":name,"tool_call_id":ident,"content":body}]
        old="<path>/workspace/a.js</path><type>file</type><content>"+"a"*2600+"</content>"
        failure="[native bash observation; exit=1]\\n"+"failure"*900
        latest="<path>/workspace/b.js</path><type>file</type><content>"+"b"*6000+"</content>"
        messages=[*rnd("read","old",old),*rnd("bash","failure",failure),*rnd("read","latest",latest)]
        with tempfile.TemporaryDirectory() as d:
            candidates=list(_page_read_observations(messages,Path(d)/"archive"))
            self.assertEqual(len(candidates),2)
            first,rows=candidates[0]
            self.assertEqual(first[3],messages[3]);self.assertEqual(first[5],messages[5])
            self.assertNotEqual(first[1],messages[1])
            last,rows=candidates[-1]
            self.assertEqual(last[3],messages[3])
            self.assertIn(latest[:512],last[5]["content"])
            self.assertIn(latest[-256:],last[5]["content"])
            self.assertTrue(any(Path(r["archive_path"]).read_text()==latest for r in rows))
            self.assertEqual(messages[5]["content"],latest)

    def test_historical_non_read_tool_result_is_reversibly_projected(self):
        from runtime.mimo_harness import _page_read_observations, COMPACTION_TOOL_RESULT_LIMIT
        from pathlib import Path
        import hashlib, tempfile
        def rnd(name, ident, body):
            return [{"role":"assistant","tool_calls":[{"id":ident,"function":{"name":name}}]},
                    {"role":"tool","name":name,"tool_call_id":ident,"content":body}]
        body = "repo map\n" + ("x" * (COMPACTION_TOOL_RESULT_LIMIT + 128))
        messages = [*rnd("repo_map", "old-map", body),
                    *rnd("repo_map", "latest-map", "current failure and next action")]
        original = [dict(row) for row in messages]
        with tempfile.TemporaryDirectory() as directory:
            options = list(_page_read_observations(messages, Path(directory) / "archive"))
            self.assertEqual(len(options), 1)
            projected, rows = options[0]
            self.assertEqual(messages, original)
            self.assertTrue(projected[1]["content"].startswith("[paged native repo_map observation"))
            self.assertEqual(projected[3], messages[3])
            self.assertEqual(Path(rows[0]["archive_path"]).read_bytes(), body.encode())
            self.assertEqual(rows[0]["sha256"], hashlib.sha256(body.encode()).hexdigest())
            self.assertLess(len(projected[1]["content"]), len(body))
            self.assertEqual(list(_page_read_observations(projected, Path(directory) / "archive")), [])

    def test_registered_observation_read_checks_exact_bytes_and_range(self):
        from runtime.mimo_harness import _verified_observation_range
        import hashlib
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory).resolve(); path=root/"a.txt"
            raw="日本語\nlast\n".encode(); path.write_bytes(raw)
            digest=hashlib.sha256(raw).hexdigest()
            read=lambda offset,limit,**kw:_verified_observation_range(path,root,digest,len(raw),offset,limit,**kw)
            self.assertEqual(read(2,1),("last\n",2,1))
            self.assertEqual(read(1,3,byte_range=True)[0],"日")
            for offset,limit in [(0,1),(3,1),(1,0),(True,1)]:
                with self.assertRaises(ValueError):read(offset,limit)
            with self.assertRaises(ValueError):read(1,1,byte_range=True)
            with self.assertRaises(ValueError):read(1,1,max_bytes=3)
            path.write_bytes(b"x"*len(raw))
            with self.assertRaises(ValueError):read(1,1)
            path.unlink(); outside=root/"other"; outside.write_bytes(raw); path.symlink_to(outside)
            with self.assertRaises(ValueError):read(1,1)

    def test_wire_body_merges_sdk_overrides(self):
        from runtime.mimo_harness import _preflight_and_wire_kwargs
        body,wire=_preflight_and_wire_kwargs({"temperature":0.6,"max_tokens":2048,"stream":False},
                                             {"extra_body":{"max_tokens":3072},"tools":[]})
        self.assertEqual(body,{"temperature":0.6,"max_tokens":3072,"stream":False,"tools":[]})
        self.assertEqual(wire["extra_body"]["max_tokens"],body["max_tokens"])

    def test_native_sdk_actual_wire_matches_admitted_generation_and_tools(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread
        from mimoagent.models.openai_chat import OpenAIChatModel
        from runtime.mimo_harness import _preflight_and_wire_kwargs, _call_unwrapped_query
        messages=[{"role":"user","content":"original task"}]
        seen=[]
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_POST(self):
                seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                raw=json.dumps({"id":"test","object":"chat.completion","created":0,"model":"local","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"ok"}}]}).encode()
                self.send_response(200);self.send_header("Content-Type","application/json");self.send_header("Content-Length",str(len(raw)));self.end_headers();self.wfile.write(raw)
        with ThreadingHTTPServer(("127.0.0.1",0),Handler) as server:
            thread=Thread(target=server.serve_forever,daemon=True);thread.start()
            defaults={"base_url":f"http://127.0.0.1:{server.server_port}/v1","api_key":"test-only","temperature":0.6,"max_tokens":2048,"stream":False}
            try:
                model=OpenAIChatModel(model_name="local",model_kwargs=defaults,max_retries=0,timeout=3.0)
                try:
                    for kwargs in ({},{"tools":[],"max_tokens":512},{"extra_body":{"max_tokens":3072}}):
                        measured,wire=_preflight_and_wire_kwargs(defaults,kwargs)
                        _call_unwrapped_query(OpenAIChatModel,model,messages,wire)
                        sent=seen[-1]
                        # Native SDK omits false stream on the non-streaming path.
                        sent.setdefault("stream",False)
                        self.assertEqual(sent,{"model":"local","messages":messages,**measured})
                finally:
                    model.client.close()
            finally:
                server.shutdown();thread.join(timeout=3)

    def test_per_call_token_delta_never_guesses_missing_cache_telemetry(self):
        from runtime.mimo_harness import _model_token_delta
        a={"input_tokens":1000,"output_tokens":20,"cache_read_tokens":800,"cache_creation_tokens":None}
        b={"input_tokens":2200,"output_tokens":60,"cache_read_tokens":1800,"cache_creation_tokens":None}
        self.assertEqual(_model_token_delta(a,b),{"input_tokens":1200,"output_tokens":40,"cache_read_tokens":1000,"cache_creation_tokens":None,"input_tokens_not_cached":200})
        b["cache_read_tokens"]=None
        self.assertIsNone(_model_token_delta(a,b)["input_tokens_not_cached"])

    def test_llama_timings_keep_measured_phase_and_cache_fields_only(self):
        from runtime.mimo_harness import _llama_timings, _performance_phase_totals
        timings = _llama_timings({
            "prompt_n": 1200, "prompt_ms": 345.5,
            "predicted_n": 40, "predicted_ms": 7100,
            "cache_n": 900, "private_trace": "discard",
        })
        self.assertEqual(timings, {
            "prompt_n": 1200, "prompt_ms": 345.5,
            "predicted_n": 40, "predicted_ms": 7100,
            "cache_n": 900,
        })
        self.assertEqual(_performance_phase_totals([
            {"provider_timings": timings, "ttft_ms": 125.0},
            {"provider_timings": None},
        ]), {
            "ttft_seconds": 0.125,
            "ttft_measurements": 1,
            "ttft_proxy_prompt_ms": 345.5,
            "prefill_seconds": 0.3455,
            "decode_seconds": 7.1,
            "provider_timing_requests": 1,
            "provider_timing_unknown_reason": None,
            "ttft_source": "harness_first_meaningful_stream_event",
        })

    def test_llama_timings_missing_stays_unknown(self):
        from runtime.mimo_harness import _llama_timings, _performance_phase_totals
        self.assertIsNone(_llama_timings({"timings": "not-a-measurement"}))
        result = _performance_phase_totals([{"provider_timings": None}])
        self.assertIsNone(result["ttft_seconds"])
        self.assertEqual(result["ttft_measurements"], 0)
        self.assertIsNone(result["ttft_proxy_prompt_ms"])
        self.assertIsNone(result["prefill_seconds"])
        self.assertIsNone(result["decode_seconds"])
        self.assertEqual(result["provider_timing_requests"], 0)

    def test_stream_payload_detection_ignores_empty_role_chunk(self):
        from runtime.mimo_harness import _stream_delta_has_payload
        empty = type("Delta", (), {"content": None, "reasoning_content": None, "reasoning_signature": None, "tool_calls": []})()
        content = type("Delta", (), {"content": "first", "reasoning_content": None, "reasoning_signature": None, "tool_calls": []})()
        tool = type("Delta", (), {"content": None, "reasoning_content": None, "reasoning_signature": None, "tool_calls": [{"index": 0}]})()
        self.assertFalse(_stream_delta_has_payload(empty))
        self.assertTrue(_stream_delta_has_payload(content))
        self.assertTrue(_stream_delta_has_payload(tool))

    def test_native_bash_archive_before_truncation_no_duplicate_effect(self):
        from runtime.mimo_harness import _BashObservationArchive, _install_bash_observation_archive
        from mimoagent.tools.mimocode.bash import BashTool
        from mimoagent.environments.local import LocalEnvironment
        from types import SimpleNamespace
        from pathlib import Path
        import tempfile, hashlib
        with tempfile.TemporaryDirectory() as value:
            root=Path(value)
            archive=_BashObservationArchive(root/"archive",sensitive_values=("example-private-key",))
            tool=BashTool({"max_output_bytes":16384,"max_output_lines":800})
            agent=SimpleNamespace(tool_registry=SimpleNamespace(get=lambda name:tool),_emit_outcome=lambda call,outcome:None)
            _install_bash_observation_archive(agent,archive)
            env=LocalEnvironment(cwd=value)
            command="printf x >> count; python3 -c 'print(\"日本語\"*12000); print(\"TAIL\")'; exit 7"
            out=tool.execute({"command":command,"description":"test exact original output"}, {"env":env,"state":{"cwd":value}})
            agent._emit_outcome({"id":"real-tool-1"},out.to_dict())
            row=archive.receipt()[0]
            self.assertEqual((root/"count").read_text(),"x")
            self.assertEqual(row["returncode"],7)
            self.assertEqual(row["tool_call_id"],"real-tool-1")
            self.assertFalse(out.success)
            self.assertIn("exit code 7",out.output)
            self.assertTrue(row["integrity_verified"])
            expected=("日本語"*12000+"\nTAIL\n").encode()
            self.assertEqual(Path(row["archive_path"]).read_bytes(),expected)
            self.assertEqual(row["sha256"],hashlib.sha256(expected).hexdigest())
            self.assertLess(len(out.output.encode()),6000)
            self.assertIn("TAIL",out.output)
            self.assertIn(row["archive_path"],out.output)
            Path(row["archive_path"]).write_text("changed")
            self.assertEqual(archive.receipt()[0]["status"],"UNKNOWN")

    def test_native_bash_archive_partial_and_secret_are_not_complete(self):
        from runtime.mimo_harness import _BashObservationArchive
        from pathlib import Path
        import tempfile
        with tempfile.TemporaryDirectory() as value:
            a=_BashObservationArchive(Path(value),sensitive_values=("secret-value",))
            r,oid=a.capture({"output":"partial","returncode":None,"reason":"client_timeout"},command="test",cwd="/workspace")
            self.assertEqual(a.records[oid]["status"],"PARTIAL_UNKNOWN")
            self.assertIn("partial",r["output"])
            r,oid=a.capture({"output":"secret-value","returncode":0},command="test",cwd="/workspace")
            self.assertEqual(a.records[oid]["status"],"REDACTED_UNKNOWN")
            self.assertIsNone(a.records[oid]["archive_path"])
            self.assertNotIn("secret-value",r["output"])

    def test_native_read_preserves_selected_long_line_before_native_formatting(self):
        from runtime.mimo_harness import _BashObservationArchive, _install_bash_observation_archive, _install_read_observation_archive
        from mimoagent.tools.mimocode.bash import BashTool
        from mimoagent.tools.mimocode.read import ReadTool
        from types import SimpleNamespace
        from pathlib import Path
        import tempfile
        raw="1\t"+"日本語"*2000+"\n2\tEND\n"
        class NativeReadEnv:
            def execute(self,command,cwd="",timeout=None):
                if 'echo "FILE"' in command:return {"output":"FILE\n","returncode":0}
                if 'echo "OK"' in command:return {"output":"OK\n","returncode":0}
                if "awk" in command:return {"output":"2\n","returncode":0}
                if "nl -ba" in command:return {"output":raw,"returncode":0}
                raise AssertionError(command)
        with tempfile.TemporaryDirectory() as value:
            a=_BashObservationArchive(Path(value))
            tools={"bash":BashTool({}),"read":ReadTool({"max_output_bytes":4096,"max_line_length":2000})}
            agent=SimpleNamespace(tool_registry=SimpleNamespace(get=tools.get),_emit_outcome=lambda call,outcome:None)
            _install_bash_observation_archive(agent,a);_install_read_observation_archive(agent,a)
            outcome=tools["read"].execute({"file_path":"/workspace/a.js","offset":1,"limit":2},{"env":NativeReadEnv(),"state":{"cwd":"/workspace"}})
            agent._emit_outcome({"id":"read-1"},outcome.to_dict())
            row=a.receipt()[0]
            self.assertTrue(outcome.success);self.assertEqual(row["tool"],"read")
            self.assertEqual(row["tool_call_id"],"read-1")
            self.assertEqual(Path(row["archive_path"]).read_bytes(),raw.encode())
            self.assertIn(row["archive_path"],outcome.output)
            self.assertIn("retained native observation index",a.index_message())
            self.assertEqual(a.receipt()[0]["status"],"COMPLETE_NATIVE_TEXT")
            context={"env":NativeReadEnv(),"state":{"cwd":"/workspace"}}
            locator=row["archive_path"]
            got=tools["read"].execute({"file_path":locator,"offset":2,"limit":1},context)
            self.assertTrue(got.success); self.assertTrue(got.output.endswith("2\tEND\n"))
            other=Path(value)/"native-observations"/"different-run"/"other.txt"
            other.parent.mkdir(parents=True); other.write_text("other run")
            self.assertFalse(tools["read"].execute({"file_path":str(other)},context).success)
            Path(locator).write_text("tampered")
            self.assertFalse(tools["read"].execute({"file_path":locator},context).success)


    def test_native_abnormal_terminal_states_do_not_return_success_exit(self):
        from runtime.mimo_harness import _native_run_exit_code
        self.assertEqual(_native_run_exit_code("Idle"),0)
        for status in ("ModelQueryError","LimitsExceeded","InfraError","FAILED",None,"UNKNOWN"):
            self.assertEqual(_native_run_exit_code(status),1)

    def test_native_resume_restores_exact_candidate_without_changing_original(self):
        from runtime.mimo_harness import _restore_native_candidate, HarnessError
        from pathlib import Path
        import tempfile, subprocess, hashlib, json, shutil
        sha=lambda raw:hashlib.sha256(raw).hexdigest()
        with tempfile.TemporaryDirectory() as value:
            root=Path(value);src=root/"source";src.mkdir()
            def git(*args,cwd=src):
                return subprocess.check_output(["git",*args],cwd=cwd,stderr=subprocess.DEVNULL)
            git("init","-q");(src/"a").write_text("original\n");git("add",".")
            git("-c","user.name=test","-c","user.email=test@example.invalid","commit","-qm","base")
            rev=git("rev-parse","HEAD").decode().strip()
            work=root/"work";shutil.copytree(src,work)
            (work/"a").write_text("candidate\n")
            patch=git("diff","--binary",rev,cwd=work)
            (work/"a").write_text("original\n")
            prior=root/"prior";prior.mkdir()
            receipt={"schema":"ai-core.mimo-harness-receipt/v1","source_revision":rev,"task":"original task","candidate":{"revision":rev,"bytes":len(patch),"patch_sha256":sha(patch)}}
            failure={"schema":"ai-core.mimo-public-failure/v1","source_revision":rev,"candidate_patch_sha256":sha(patch),"status":"FAIL","observations":[{"exit":1,"actual":"bad"}]}
            contents={"receipt.json":json.dumps(receipt).encode(),"candidate.patch":patch,"failure.json":json.dumps(failure).encode()}
            for name,raw in contents.items():(prior/name).write_bytes(raw)
            binding={"schema":"ai-core.mimo-resume/v1","source_revision":rev,"receipt_sha256":sha(contents["receipt.json"]),"patch_sha256":sha(patch),"failure_sha256":sha(contents["failure.json"])}
            m=prior/"manifest.json";m.write_text(json.dumps(binding))
            digest=sha(m.read_bytes())
            # A coherent manifest can still splice a different same-size patch
            # into a receipt. Reject before applying either patch.
            bad_receipt={**receipt,"candidate":{**receipt["candidate"],"patch_sha256":"0"*64}}
            bad_raw=json.dumps(bad_receipt).encode()
            (prior/"receipt.json").write_bytes(bad_raw)
            m.write_text(json.dumps({**binding,"receipt_sha256":sha(bad_raw)}))
            with self.assertRaisesRegex(HarnessError,"MIMO_RESUME_CANDIDATE_BINDING_MISMATCH"):
                _restore_native_candidate(work,rev,"original task",str(m),sha(m.read_bytes()))
            self.assertEqual((work/"a").read_text(),"original\n")
            (prior/"receipt.json").write_bytes(contents["receipt.json"])
            m.write_text(json.dumps(binding))
            context,evidence=_restore_native_candidate(work,rev,"original task",str(m),digest)
            with self.assertRaisesRegex(HarnessError,"MIMO_RESUME_WORKSPACE_NOT_PRISTINE"):
                _restore_native_candidate(work,rev,"original task",str(m),digest)
            self.assertEqual((work/"a").read_text(),"candidate\n")
            self.assertEqual((src/"a").read_text(),"original\n")
            self.assertEqual((prior/"candidate.patch").read_bytes(),patch)
            self.assertIn('"actual": "bad"',context)
            self.assertEqual(evidence["patch_sha256"],sha(patch))
            with self.assertRaises(HarnessError):_restore_native_candidate(work,rev,"different task",str(m),digest)
            (prior/"failure.json").write_text("{}")
            with self.assertRaises(HarnessError):_restore_native_candidate(work,rev,"original task",str(m),digest)

    def test_context_window_is_explicit_and_bounded(self):
        self.assertEqual(_context_window(None), 16384)
        self.assertEqual(_context_window("16384"), 16384)
        with self.assertRaisesRegex(HarnessError, "MIMO_CONTEXT_WINDOW_INVALID"):
            _context_window("not-a-number")
        with self.assertRaisesRegex(HarnessError, "MIMO_CONTEXT_WINDOW_INVALID"):
            _context_window(512)

    def test_public_mimocode_local_compaction_rebuild_is_non_generative(self):
        messages=[
            {"role":"system","content":"system"},
            {"role":"user","content":"original task"},
            {"role":"assistant","tool_calls":[{"id":"call-1","function":{"name":"read"}}]},
            {"role":"tool","name":"read","tool_call_id":"call-1","content":"large observation"},
            {"role":"user","content":"continue after the failed check"},
        ]
        projected, receipt = _mimocode_local_compaction_projection(messages, max_user_tokens=512)
        self.assertTrue(projected)
        self.assertEqual(receipt["asset"], "MiMoCode.build_local_compacted_history")
        self.assertFalse(receipt["generative"])
        self.assertTrue(any(row.get("role")=="user" and "original task" in row.get("content", "") for row in projected))
        self.assertTrue(any(row.get("role")=="user" and "No model-generated compaction summary" in row.get("content", "") for row in projected))
        self.assertFalse(any(row.get("role") in ("assistant", "tool") for row in projected))

    def test_context_insufficient_is_recovered_by_existing_compaction(self):
        self.assertTrue(_is_compaction_retryable("LOCAL_CHAT_CONTEXT_INSUFFICIENT"))
        self.assertTrue(_is_compaction_retryable("MIMO_CONTEXT_BUDGET_EXCEEDED"))
        self.assertFalse(_is_compaction_retryable("LOCAL_CHAT_TOKEN_BUDGET_UNAVAILABLE"))
    def test_failure_classes_keep_preflight_and_inference_distinct(self):
        self.assertEqual(
            _failure_class(stage="token_preflight", code="LOCAL_CHAT_TOKEN_BUDGET_UNAVAILABLE", http_status=503),
            "tokenizer_or_preflight_backend",
        )
        self.assertEqual(
            _failure_class(stage="token_preflight", code="LOCAL_CHAT_CONTEXT_INSUFFICIENT", http_status=422),
            "context_budget",
        )
        self.assertEqual(
            _failure_class(stage="inference", code="UPSTREAM_UNAVAILABLE", http_status=503),
            "inference_transport",
        )
        self.assertEqual(
            _failure_class(stage="inference", code="TimeoutError"),
            "inference_timeout",
        )

    def test_mimocode_tool_output_budget_reuses_native_configs(self):
        specs = _mimocode_tool_specs(("read", "bash", "repo_map"))
        self.assertEqual(specs[0]["config"]["max_output_bytes"], 16_384)
        self.assertEqual(specs[0]["config"]["max_view_lines"], 1_200)
        self.assertEqual(specs[1]["config"]["max_output_lines"], 800)
        self.assertNotIn("config", specs[2])

    def test_request_body_drops_client_only_options(self):
        result = _request_kwargs(
            {"base_url": "http://gate/v1", "api_key": "secret", "max_tokens": 512,
             "extra_headers": {"X-AI-Core-Client": "mimo-harness"}},
            {"tools": [{"type": "function"}]},
        )
        self.assertEqual(result, {"max_tokens": 512, "tools": [{"type": "function"}]})

    def test_preflight_uses_native_budget_and_does_not_clamp(self):
        with patch("runtime.mimo_harness.urllib.request.urlopen", return_value=FakeResponse({
            "object": "chat.completion.input_tokens", "model": "/models/MiMo-V2.6-Distill-Qwen-9B-Q4_K_M.gguf",
            "context_tokens": 8192, "input_tokens": 4000,
            "output_tokens_available": 4160, "requested_max_tokens": 512,
            "effective_max_tokens": 512, "margin_tokens": 32,
        })) as opened, patch("runtime.mimo_harness.json.load", side_effect=fake_json_load):
            result = preflight_budget(
                base_url="http://127.0.0.1:18189/v1", api_key="x",
                model="/models/MiMo-V2.6-Distill-Qwen-9B-Q4_K_M.gguf",
                messages=[{"role": "user", "content": "task"}],
                request_kwargs={"max_tokens": 512},
            )
        self.assertEqual(result["input_tokens"], 4000)
        request = opened.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:18189/v1/chat/completions/input_tokens")
        self.assertEqual(request.headers["X-ai-core-client"], "mimo-harness")

    def test_preflight_rejects_insufficient_output_instead_of_shortening(self):
        with patch("runtime.mimo_harness.urllib.request.urlopen", return_value=FakeResponse({
            "object": "chat.completion.input_tokens", "model": "mimo",
            "context_tokens": 8192, "input_tokens": 7900,
            "output_tokens_available": 260, "requested_max_tokens": 512,
            "effective_max_tokens": 260, "margin_tokens": 32,
        })) as opened, patch("runtime.mimo_harness.json.load", side_effect=fake_json_load):
            with self.assertRaisesRegex(HarnessError, "MIMO_CONTEXT_BUDGET_EXCEEDED"):
                preflight_budget(
                    base_url="http://gate/v1", api_key="x", model="mimo",
                    messages=[], request_kwargs={"max_tokens": 512},
                )
        self.assertEqual(opened.call_count, 1)

    def test_preflight_rejects_stale_context_configuration(self):
        with patch("runtime.mimo_harness.urllib.request.urlopen", return_value=FakeResponse({
            "object": "chat.completion.input_tokens", "model": "mimo",
            "context_tokens": 8192, "input_tokens": 100,
            "output_tokens_available": 8060, "requested_max_tokens": 512,
            "effective_max_tokens": 512, "margin_tokens": 32,
        })) as opened, patch("runtime.mimo_harness.json.load", side_effect=fake_json_load):
            with self.assertRaisesRegex(HarnessError, "MIMO_CONTEXT_WINDOW_MISMATCH"):
                preflight_budget(
                    base_url="http://gate/v1", api_key="x", model="mimo",
                    messages=[], request_kwargs={"max_tokens": 512},
                    expected_context_window=16384,
                )
        self.assertEqual(opened.call_count, 1)

    def test_preflight_rejects_mismatched_identity_and_arithmetic(self):
        base={"object":"chat.completion.input_tokens", "model":"/models/mimo.gguf",
              "context_tokens":8192,"input_tokens":4000,"output_tokens_available":4160,
              "requested_max_tokens":512,"effective_max_tokens":512,"margin_tokens":32}
        variants=(dict(base,model="/models/wrong.gguf"),dict(base,object="response.input_tokens"),
                  dict(base,input_tokens=0),dict(base,context_tokens=0),dict(base,margin_tokens=30),
                  dict(base,requested_max_tokens=256),dict(base,output_tokens_available=9999),
                  dict(base,effective_max_tokens=1024),dict(base,input_tokens=8100),
                  {k:v for k,v in base.items() if k!="model"})
        for payload in variants:
            with self.subTest(payload=payload), patch("runtime.mimo_harness.urllib.request.urlopen",return_value=FakeResponse(payload)), patch("runtime.mimo_harness.json.load",side_effect=fake_json_load):
                with self.assertRaisesRegex(HarnessError,"MIMO_PREFLIGHT_INVALID"):
                    preflight_budget(base_url="http://gate/v1",api_key="x",model="/models/mimo.gguf",
                                     messages=[],request_kwargs={"max_tokens":512})
        with patch("runtime.mimo_harness.urllib.request.urlopen",return_value=FakeResponse(base)), patch("runtime.mimo_harness.json.load",side_effect=fake_json_load):
            result=preflight_budget(base_url="http://gate/v1",api_key="x",model="mimo9b//models/mimo.gguf",
                                    messages=[],request_kwargs={"max_tokens":512})
        self.assertEqual(result,base)

    def test_preflight_disallows_overriding_bound_model_or_messages(self):
        for kwargs in ({"model":"/models/other.gguf"},{"messages":[{"role":"user","content":"other"}]}):
            with self.subTest(kwargs=kwargs), patch("runtime.mimo_harness.urllib.request.urlopen") as opened:
                with self.assertRaisesRegex(HarnessError,"MIMO_PREFLIGHT_BODY_BINDING_INVALID"):
                    preflight_budget(base_url="http://gate/v1",api_key="x",model="/models/mimo.gguf",
                        messages=[],request_kwargs={"max_tokens":512,**kwargs})
                opened.assert_not_called()

    def test_candidate_checkpoint_uses_temporary_index_without_mutating_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            candidate = Path(tmp) / "candidate"
            repo.mkdir()
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
            (repo / "file.txt").write_text("base\n")
            subprocess.run(["git", "add", "file.txt"], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-qm", "base"], cwd=repo, check=True)
            (repo / "file.txt").write_text("changed\n")
            checkpoint = _snapshot_candidate_checkpoint(repo, candidate, "HEAD", 1)
            self.assertIsNotNone(checkpoint)
            self.assertGreater(checkpoint["bytes"], 0)
            self.assertEqual(subprocess.check_output(["git", "diff", "--cached"], cwd=repo, text=True), "")
            self.assertEqual((repo / "file.txt").read_text(), "changed\n")

    def _checkpoint_fixture(self, tmp):
        repo = Path(tmp) / "repo"
        candidate_dir = Path(tmp) / "candidate"
        repo.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
        file = repo / "file.txt"
        file.write_text("base\n", encoding="utf-8")
        subprocess.run(["git", "add", "file.txt"], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-qm", "base"], cwd=repo, check=True)
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
        file.write_text("changed\n", encoding="utf-8")
        checkpoint = _snapshot_candidate_checkpoint(repo, candidate_dir, revision, 1)
        file.write_text("base\n", encoding="utf-8")
        candidate = _collect_candidate(repo, candidate_dir, revision)
        self.assertEqual(candidate["bytes"], 0)
        return repo, candidate_dir, checkpoint, candidate

    def test_checkpoint_recovery_preserves_valid_unaccepted_candidate_and_status(self):
        from runtime.mimo_harness import _recover_checkpoint_candidate
        with tempfile.TemporaryDirectory() as tmp:
            repo, _, checkpoint, candidate = self._checkpoint_fixture(tmp)
            expected = Path(checkpoint["patch"]).read_bytes()
            expected_status = Path(checkpoint["status"]).read_bytes()
            self.assertEqual(checkpoint["status_sha256"], hashlib.sha256(expected_status).hexdigest())
            manifest = json.loads((Path(checkpoint["status"]).parent / "step-0001.manifest.json").read_text())
            self.assertEqual(manifest["status_sha256"], checkpoint["status_sha256"])
            with patch("runtime.mimo_harness.shutil.copyfile", side_effect=AssertionError("non-atomic publication")):
                recovered = _recover_checkpoint_candidate(candidate, [checkpoint])
            self.assertEqual(Path(recovered["patch"]).read_bytes(), expected)
            self.assertEqual(Path(recovered["status"]).read_bytes(), expected_status)
            self.assertEqual(recovered["bytes"], len(expected))
            self.assertEqual(recovered["patch_sha256"], hashlib.sha256(expected).hexdigest())
            self.assertEqual(recovered["source"], "step_checkpoint")
            self.assertEqual(recovered["checkpoint_step"], 1)
            self.assertEqual((repo / "file.txt").read_text(encoding="utf-8"), "base\n")
            self.assertEqual(subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True), "")

    def test_checkpoint_recovery_rejects_tampered_patch_or_status_before_publication(self):
        from runtime.mimo_harness import _recover_checkpoint_candidate
        for field in ("patch", "status"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                _, _, checkpoint, candidate = self._checkpoint_fixture(tmp)
                Path(checkpoint[field]).write_bytes(b"tampered")
                recovered = _recover_checkpoint_candidate(candidate, [checkpoint])
                self.assertEqual(recovered["bytes"], 0)
                self.assertEqual(recovered["checkpoint_reuse"]["status"], "REJECTED")
                self.assertEqual(recovered["checkpoint_reuse"]["reason"], "MIMO_CHECKPOINT_INTEGRITY_FAILED")
                self.assertEqual(Path(candidate["patch"]).read_bytes(), b"")
                self.assertEqual(Path(candidate["status"]).read_bytes(), b"")
                self.assertEqual(Path(checkpoint[field]).read_bytes(), b"tampered")

    def test_checkpoint_recovery_never_replaces_nonempty_final_candidate(self):
        from runtime.mimo_harness import _recover_checkpoint_candidate
        with tempfile.TemporaryDirectory() as tmp:
            repo, directory, checkpoint, _ = self._checkpoint_fixture(tmp)
            (repo / "file.txt").write_text("final\n", encoding="utf-8")
            candidate = _collect_candidate(repo, directory, "HEAD")
            expected = Path(candidate["patch"]).read_bytes()
            self.assertEqual(_recover_checkpoint_candidate(candidate,[checkpoint]),candidate)
            self.assertEqual(Path(candidate["patch"]).read_bytes(), expected)

    def test_clean_source_is_cloned_and_candidate_is_saved_separately(self):
        with tempfile.TemporaryDirectory() as source_dir, tempfile.TemporaryDirectory() as work_dir, tempfile.TemporaryDirectory() as candidate_dir:
            source = Path(source_dir)
            work = Path(work_dir) / "workspace"
            candidate = Path(candidate_dir)
            subprocess.run(["git", "init", "-q", str(source)], check=True)
            subprocess.run(["git", "-C", str(source), "config", "user.email", "test@example.invalid"], check=True)
            subprocess.run(["git", "-C", str(source), "config", "user.name", "test"], check=True)
            (source / "main.py").write_text("value = 1\n", encoding="utf-8")
            (source / "run.sh").write_text("#!/bin/sh\n", encoding="utf-8")
            os.chmod(source / "run.sh", 0o755)
            subprocess.run(["git", "-C", str(source), "add", "main.py", "run.sh"], check=True)
            subprocess.run(["git", "-C", str(source), "commit", "-qm", "fixture"], check=True)
            revision = _prepare_workspace(source, work)
            self.assertEqual(revision, subprocess.check_output(["git", "-C", str(work), "rev-parse", "HEAD"], text=True).strip())
            self.assertEqual((work / "run.sh").stat().st_mode & 0o777, 0o755)
            (work / "main.py").write_text("value = 2\n", encoding="utf-8")
            result = _collect_candidate(work, candidate, revision)
            self.assertTrue(Path(result["patch"]).read_bytes())
            self.assertEqual((source / "main.py").read_text(encoding="utf-8"), "value = 1\n")

    def test_dirty_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as source_dir, tempfile.TemporaryDirectory() as work_dir:
            source = Path(source_dir)
            subprocess.run(["git", "init", "-q", str(source)], check=True)
            subprocess.run(["git", "-C", str(source), "config", "user.email", "test@example.invalid"], check=True)
            subprocess.run(["git", "-C", str(source), "config", "user.name", "test"], check=True)
            (source / "main.py").write_text("value = 1\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(source), "add", "main.py"], check=True)
            subprocess.run(["git", "-C", str(source), "commit", "-qm", "fixture"], check=True)
            (source / "main.py").write_text("value = 2\n", encoding="utf-8")
            with self.assertRaisesRegex(HarnessError, "MIMO_SOURCE_NOT_CLEAN"):
                _prepare_workspace(source, Path(work_dir) / "workspace")

    def test_receipt_removes_reasoning_fields_only(self):
        result = _safe_messages([{
            "role": "assistant", "content": "answer",
            "reasoning_content": "hidden",
            "tool_calls": [{"id": "call-1"}],
        }])
        self.assertEqual(result, [{"role": "assistant", "content": "answer", "tool_calls": [{"id": "call-1"}]}])

    def test_receipt_redacts_runtime_credentials_recursively(self):
        result = _safe_messages([{
            "role": "tool",
            "content": "Authorization Bearer secret-token",
            "tool_calls": [{"function": {"arguments": "secret-token"}}],
        }], sensitive_values=("secret-token",))
        self.assertNotIn("secret-token", json.dumps(result))
        self.assertIn("[REDACTED]", json.dumps(result))

    def test_receipt_records_effective_generation_settings(self):
        class FakeModel:
            token_stats = None
            config = type("Config", (), {"model_name": "mimo"})()

        receipt = build_receipt(
            type("Agent", (), {"model": FakeModel(), "messages": []})(),
            "DONE",
            "ok",
            task="task",
            preflight=[],
            generation={"temperature": 1.0, "max_tokens": 512, "stream": False},
            capability_profile={"schema": "ai-core.mimo-capability-profile/v1", "tool_catalogue": ["compact"]},
            request_metrics=[{"status": "ok", "phase": "tool_turn", "wall_seconds": 1.25,
                              "input_tokens": 120, "requested_max_tokens": 512,
                              "effective_max_tokens": 512}],
            started_at="2026-12-14T00:00:00+00:00",
            finished_at="2026-12-14T00:00:01+00:00",
        )
        self.assertEqual(receipt["generation"]["temperature"], 1.0)
        self.assertEqual(receipt["capability_profile"]["tool_catalogue"], ["compact"])
        self.assertEqual(receipt["performance"]["request_metrics"][0]["input_tokens"], 120)
        self.assertEqual(receipt["performance"]["started_at"], "2026-12-14T00:00:00+00:00")
        self.assertIsNone(receipt["performance"]["ttft_seconds"])


    def test_execution_identity_preserves_unknowns_without_fabrication(self):
        identity = _execution_identity(
            source_revision="source-sha",
            model_name="/models/mimo.gguf",
            base_url="http://127.0.0.1:18189/v1",
            context_window=16384,
            capability_profile={"schema": "ai-core.mimo-capability-profile/v1"},
        )
        self.assertEqual(identity["source_revision"], "source-sha")
        self.assertEqual(identity["context_window"], 16384)
        self.assertEqual(identity["model_weight_digest"], "UNKNOWN")
        self.assertEqual(identity["harness_image_digest"], "UNKNOWN")
    def test_rejected_length_stream_is_outside_the_accepted_output_ledger(self):
        from types import SimpleNamespace
        from runtime.mimo_harness import (
            HarnessError, _length_budget_retry_allowed, _record_checkpoint,
            _snapshot_candidate_checkpoint, _validate_native_stream_result,
        )
        accepted_output_tokens = 53 + 46 + 46
        usage = SimpleNamespace(input_tokens=9255, output_tokens=1152)
        with self.assertRaises(HarnessError) as caught:
            _validate_native_stream_result(usage, {"content": "explanation"}, "length")
        account = caught.exception.details
        self.assertEqual(account["scope"], "rejected_stream")
        self.assertFalse(account["cumulative"])
        self.assertEqual(account["output_tokens"], 1152)
        self.assertEqual(account["tool_calls"], 0)
        self.assertEqual(account["truncation_kind"], "body")
        self.assertTrue(account["body_truncated"])
        self.assertFalse(account["tool_call_truncated"])
        self.assertTrue(account["accepted_output_excluded"])
        self.assertNotEqual(accepted_output_tokens, account["output_tokens"])
        self.assertTrue(_length_budget_retry_allowed(caught.exception))
        self.assertTrue(_length_budget_retry_allowed(caught.exception, recovery_count=1))
        self.assertFalse(_length_budget_retry_allowed(caught.exception, recovery_count=2))
        partial = {"content": None, "tool_calls": [
            {"id": "call_1", "function": {"name": "edit", "arguments": "{"}},
        ]}
        with self.assertRaises(HarnessError) as tool_cut:
            _validate_native_stream_result(SimpleNamespace(input_tokens=20, output_tokens=8), partial, "length")
        self.assertEqual(tool_cut.exception.details["tool_calls"], 1)
        self.assertEqual(tool_cut.exception.details["truncation_kind"], "tool_call")
        self.assertTrue(tool_cut.exception.details["tool_call_truncated"])
        self.assertFalse(tool_cut.exception.details["body_truncated"])
        self.assertTrue(_length_budget_retry_allowed(tool_cut.exception))
        self.assertEqual(_next_adaptive_output_budget(768, 768, 16384), 1536)
        self.assertEqual(_next_adaptive_output_budget(1536, 768, 16384), 3072)
        complete = {
            "content": None,
            "tool_calls": [
                {"id": "call_complete", "function": {"name": "edit", "arguments": '{"path": "x"}'}},
            ],
        }
        validated = _validate_native_stream_result(
            SimpleNamespace(input_tokens=20, output_tokens=8), complete, "length",
        )
        self.assertEqual(validated[2], "length")
        with self.assertRaises(HarnessError) as empty_name:
            _validate_native_stream_result(
                SimpleNamespace(input_tokens=20, output_tokens=8),
                {"tool_calls": [{"id": "call_x", "function": {"name": "", "arguments": "{}"}}]},
                "length",
            )
        self.assertEqual(empty_name.exception.code, "MIMO_STREAM_LENGTH_EXHAUSTED")
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            record = _snapshot_candidate_checkpoint(repo, Path(tmp) / "candidate", "HEAD", 1)
            checkpoints: list[dict] = []
            failures: list[dict] = []
            _record_checkpoint(record, checkpoints, failures)
            self.assertEqual(checkpoints, [])
        self.assertEqual(failures[0]["error_type"], "CalledProcessError")
        self.assertIsNone(failures[0]["patch_sha256"])
        class FakeModel:
            class token_stats:
                input_tokens = 9255
                output_tokens = accepted_output_tokens
                cache_read_tokens = 0
                cache_creation_tokens = 0
            config = type("Config", (), {"model_name": "mimo"})()
        receipt = build_receipt(
            type("Agent", (), {"model": FakeModel(), "messages": []})(),
            "ModelQueryError",
            "MIMO_STREAM_LENGTH_EXHAUSTED",
            task="task",
            preflight=[],
            generation={"temperature": 0.6, "max_tokens": 1152, "stream": True},
            request_metrics=[{"stream_account": account}],
            failure={"error_code": "MIMO_STREAM_LENGTH_EXHAUSTED"},
        )
        self.assertEqual(receipt["token_usage"]["quality_output_tokens"], accepted_output_tokens)
        self.assertEqual(receipt["token_usage"]["output_tokens"], accepted_output_tokens)
        self.assertEqual(
            receipt["token_usage"]["consumed_output_tokens"],
            accepted_output_tokens + account["output_tokens"],
        )
        self.assertEqual(receipt["performance"]["rejected_streams"], [account])

    def test_compose_uses_declared_harness_image_variable(self):
        from pathlib import Path
        compose = Path(__file__).resolve().parents[1] / "compose.mimo-harness.yml"
        text = compose.read_text(encoding="utf-8")
        self.assertIn("image: ${MIMO_HARNESS_IMAGE:-ai-core-mimo-harness:local}", text)
        self.assertIn("stop_signal: SIGTERM", text)

if __name__ == "__main__":
    unittest.main()


class NativeStreamTerminalRegression(unittest.TestCase):
    def test_stream_usage_and_wire_are_aligned(self):
        from runtime.mimo_harness import _preflight_and_wire_kwargs
        body, wire = _preflight_and_wire_kwargs({"stream":True,"max_tokens":2048},{})
        self.assertEqual(body,wire)
        self.assertEqual(body["stream_options"],{"include_usage":True})
        body, wire = _preflight_and_wire_kwargs({"stream":False,"max_tokens":2048},{})
        self.assertFalse(body["stream"])
        self.assertNotIn("stream_options",wire)

    def test_actual_sdk_stream_collector_and_fail_closed_terminal(self):
        import json
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from threading import Thread
        from runtime.mimo_harness import _validate_native_stream_result, _call_unwrapped_query, HarnessError
        from mimoagent.models.openai_chat import OpenAIChatModel
        scenarios = [
            ("tool_calls", True, ['{"x":','1}'], None),
            (None, True, ['{"x":'], "MIMO_STREAM_TERMINAL_MISSING"),
            ("tool_calls", False, ['{"x":','1}'], "MIMO_STREAM_USAGE_MISSING"),
            ("length", True, ['{"x":'], "MIMO_STREAM_LENGTH_EXHAUSTED"),
            ("tool_calls", True, ['{"x":'], "MIMO_STREAM_TOOL_INCOMPLETE"),
        ]
        class Guarded(OpenAIChatModel):
            def _query(self,messages,**kwargs):
                return _call_unwrapped_query(OpenAIChatModel,self,messages,kwargs)
            def _query_streaming(self,messages,call_kwargs):
                return _validate_native_stream_result(*super()._query_streaming(messages,call_kwargs))
        for finish, usage, fragments, error in scenarios:
            calls=[]
            class Handler(BaseHTTPRequestHandler):
                def do_POST(self):
                    calls.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                    self.send_response(200)
                    self.send_header("Content-Type","text/event-stream")
                    self.end_headers()
                    def emit(choices, usage_value=None):
                        data={"id":"fixture","object":"chat.completion.chunk","created":1,"model":"fixture","choices":choices}
                        if usage_value is not None: data["usage"]=usage_value
                        self.wfile.write(("data: "+json.dumps(data)+chr(10)*2).encode())
                    for i,frag in enumerate(fragments):
                        fn={"arguments":frag}
                        tc={"index":0,"function":fn}
                        if i==0: tc.update(id="call_1",type="function");fn["name"]="read"
                        emit([{"index":0,"delta":{"tool_calls":[tc]},"finish_reason":None}])
                    if finish is not None: emit([{"index":0,"delta":{},"finish_reason":finish}])
                    if usage: emit([],{"prompt_tokens":20,"completion_tokens":8,"total_tokens":28})
                    self.wfile.write(("data: [DONE]"+chr(10)*2).encode())
                def log_message(self,*args): pass
            server=HTTPServer(("127.0.0.1",0),Handler); thread=Thread(target=server.serve_forever,daemon=True);thread.start()
            try:
                model=Guarded(model_name="fixture",model_kwargs={"base_url":f"http://127.0.0.1:{server.server_port}/v1","api_key":"fixture","stream":True,"max_tokens":8},max_retries=0)
                if error:
                    with self.assertRaisesRegex(HarnessError,error): model.query([{"role":"user","content":"fixture"}])
                else:
                    result=model.query([{"role":"user","content":"fixture"}])
                    self.assertEqual(json.loads(result["tool_calls"][0]["function"]["arguments"]),{"x":1})
                    self.assertEqual(model.token_stats.input_tokens,20)
                self.assertEqual(len(calls),1)
                self.assertTrue(calls[0]["stream"])
                self.assertTrue(calls[0]["stream_options"]["include_usage"])
            finally:
                server.shutdown();server.server_close();thread.join(timeout=5)

    def test_actual_sdk_rejects_unaccounted_output_and_reasoning_only_terminal(self):
        import json
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from threading import Thread
        from runtime.mimo_harness import _validate_native_stream_result, _call_unwrapped_query, HarnessError, _length_budget_retry_allowed
        from mimoagent.models.openai_chat import OpenAIChatModel
        cases=[
            ("tool_calls",{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read","arguments":"{}"}}]},
             {"prompt_tokens":20,"completion_tokens":0,"total_tokens":20},"MIMO_STREAM_USAGE_MISSING"),
            ("tool_calls",{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read","arguments":"{}"}}]},
             {"prompt_tokens":20,"total_tokens":20},"MIMO_STREAM_USAGE_MISSING"),
            ("stop",{"content":"visible answer"},{"prompt_tokens":20,"completion_tokens":0,"total_tokens":20},"MIMO_STREAM_USAGE_MISSING"),
            ("stop",{"reasoning_content":"PRIVATE_TEST_REASONING"},{"prompt_tokens":20,"completion_tokens":8,"total_tokens":28},"MIMO_STREAM_VISIBLE_OUTPUT_MISSING"),
            ("stop",{"content":"  ","reasoning_content":"PRIVATE_TEST_REASONING"},{"prompt_tokens":20,"completion_tokens":8,"total_tokens":28},"MIMO_STREAM_VISIBLE_OUTPUT_MISSING"),
            ("stop",{"content":"visible answer"},{"prompt_tokens":20,"completion_tokens":8,"total_tokens":28},None),
            ("tool_calls",{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read","arguments":"{}"}}]},
             {"prompt_tokens":20,"completion_tokens":8,"total_tokens":28},None),
        ]
        class Guarded(OpenAIChatModel):
            def _query(self,messages,**kwargs):
                return _call_unwrapped_query(OpenAIChatModel,self,messages,kwargs)
            def _query_streaming(self,messages,call_kwargs):
                return _validate_native_stream_result(*super()._query_streaming(messages,call_kwargs))
        for finish,delta,usage,error_code in cases:
            with self.subTest(finish=finish,delta=delta,usage=usage,error=error_code):
                calls=[]
                class Handler(BaseHTTPRequestHandler):
                    def do_POST(self):
                        calls.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                        self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
                        def emit(choices,usage_value=None):
                            data={'id':'fixture','object':'chat.completion.chunk','created':1,'model':'fixture','choices':choices}
                            if usage_value is not None:data['usage']=usage_value
                            self.wfile.write(('data: '+json.dumps(data)+'\n\n').encode())
                        emit([{'index':0,'delta':delta,'finish_reason':None}])
                        emit([{'index':0,'delta':{},'finish_reason':finish}]);emit([],usage)
                        self.wfile.write(b'data: [DONE]\n\n')
                    def log_message(self,*args):pass
                server=HTTPServer(('127.0.0.1',0),Handler);thread=Thread(target=server.serve_forever,daemon=True);thread.start()
                try:
                    model=Guarded(model_name='fixture',model_kwargs={'base_url':f'http://127.0.0.1:{server.server_port}/v1','api_key':'fixture','stream':True,'max_tokens':8},max_retries=0)
                    if error_code:
                        with self.assertRaises(HarnessError) as failure:model.query([{'role':'user','content':'fixture'}])
                        self.assertEqual(failure.exception.code,error_code)
                        self.assertFalse(_length_budget_retry_allowed(failure.exception))
                        self.assertEqual(model.token_stats.output_tokens,0)
                    else:
                        result=model.query([{'role':'user','content':'fixture'}])
                        if finish=='stop':self.assertEqual(result['content'],'visible answer')
                        else:self.assertEqual(result['tool_calls'][0]['function']['name'],'read')
                        self.assertEqual(model.token_stats.output_tokens,8)
                    self.assertEqual(len(calls),1)
                finally:
                    server.shutdown();server.server_close();thread.join(timeout=5)

    def test_suffix_first_preserves_earliest_complete_round(self):
        import tempfile
        from pathlib import Path
        from runtime.mimo_harness import _page_read_observations
        messages=[{"role":"user","content":"original"}]
        for i,n in enumerate([8000,4000,100]):
            ident="call_"+str(i)
            messages.extend([{"role":"assistant","tool_calls":[{"id":ident}]},
                {"role":"tool","name":"read","tool_call_id":ident,
                 "content":"<path>/workspace/f"+str(i)+"</path><type>file</type><content>"+("x"*n)+"</content>"}])
        with tempfile.TemporaryDirectory() as d:
            projected,archived=next(_page_read_observations(messages,Path(d)))
            self.assertEqual(projected[:4],messages[:4])
            self.assertEqual(archived[0]["tool_call_id"],"call_1")
            self.assertEqual(Path(archived[0]["archive_path"]).read_text(),messages[4]["content"])
            self.assertEqual(projected[-1],messages[-1])
    def test_length_ended_complete_tool_call_is_dispatchable(self):
        from runtime.mimo_harness import _validate_native_stream_result
        from mimoagent.models import TokenStats
        payload={"content":None,"tool_calls":[{"id":"call_1","type":"function",
            "function":{"name":"read","arguments":'{"file_path":"/workspace/src/core.cjs"}'}}]}
        token_count=TokenStats(input_tokens=20,output_tokens=8)
        result=_validate_native_stream_result(token_count,payload,"length")
        self.assertEqual(result[2],"length")
    def test_truncated_read_prefix_is_reversibly_paged(self):
        import tempfile
        from pathlib import Path
        from runtime.mimo_harness import _page_read_observations
        content = ("...output truncated...\n<path>/workspace/server/app.js</path>"
                   "<type>file</type><content>" + "x" * 5000 + "</content>")
        messages = [
            {"role": "assistant", "tool_calls": [{"id": "call_1"}]},
            {"role": "tool", "name": "read", "tool_call_id": "call_1", "content": content},
            {"role": "user", "content": "continue"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            projected, records = next(_page_read_observations(messages, Path(directory)))
            self.assertEqual(records[0]["source"], "/workspace/server/app.js")
            self.assertEqual(Path(records[0]["archive_path"]).read_text(), content)
            self.assertNotEqual(projected[1]["content"], content)

    def test_large_historical_bash_is_reversibly_paged(self):
        import tempfile
        from pathlib import Path
        from runtime.mimo_harness import _page_read_observations
        old = "[native bash observation abc; exit=0]\n" + "x" * 6000
        messages = [{"role": "assistant", "tool_calls": [{"id": "old"}]},
                    {"role": "tool", "name": "bash", "tool_call_id": "old", "content": old},
                    {"role": "assistant", "tool_calls": [{"id": "latest"}]},
                    {"role": "tool", "name": "bash", "tool_call_id": "latest", "content": "latest"}]
        with tempfile.TemporaryDirectory() as directory:
            projected, records = next(_page_read_observations(messages, Path(directory)))
            self.assertEqual(records[0]["tool_call_id"], "old")


class PhaseAHarnessContractTests(unittest.TestCase):
    def test_build_generation_receipt_seed_optional(self):
        from runtime.mimo_harness import _build_generation_receipt
        with patch("runtime.mimo_harness._cached_llama_sampler_defaults", return_value={"top_p": 0.95, "top_k": 40, "repeat_penalty": 1.0}):
            generation, request_fields = _build_generation_receipt(
                temperature=0.6, max_tokens=512, requested_max_tokens=768, stream=True, seed=42,
            )
        self.assertEqual(generation["seed"], 42)
        self.assertEqual(request_fields, {"top_p": 0.95, "top_k": 40, "repeat_penalty": 1.0})
        with patch("runtime.mimo_harness._cached_llama_sampler_defaults", return_value={"top_p": 0.95, "top_k": 40, "repeat_penalty": 1.0}):
            generation, request_fields = _build_generation_receipt(
                temperature=1.0, max_tokens=512, requested_max_tokens=512, stream=False, seed=None,
            )
        self.assertIsNone(generation["seed"])
        self.assertNotIn("seed", request_fields)

    def test_sampler_defaults_match_llama_server_help(self):
        from runtime.mimo_harness import (
            _LLAMA_SAMPLER_DEFAULTS,
            _cached_llama_sampler_defaults,
            _parse_llama_server_sampler_defaults,
        )
        help_text = "\n".join([
            "--top-k N                               top-k sampling (default: 40, 0 = disabled)",
            "--top-p N                               top-p sampling (default: 0.95, 1.0 = disabled)",
            "--repeat-penalty N                      penalize repeat sequence of tokens (default: 1.00, 1.0 = disabled)",
        ])
        self.assertEqual(_parse_llama_server_sampler_defaults(help_text), _LLAMA_SAMPLER_DEFAULTS)
        self.assertEqual(_cached_llama_sampler_defaults(), _LLAMA_SAMPLER_DEFAULTS)

    def test_ttft_proxy_prompt_ms_tracks_prompt_ms_without_touching_ttft_seconds(self):
        from runtime.mimo_harness import _performance_phase_totals
        rows = [
            {"provider_timings": {"prompt_ms": 100.25, "predicted_ms": 50}, "ttft_ms": 12.0},
            {"provider_timings": {"prompt_ms": 200.5, "predicted_ms": 25}, "ttft_ms": 18.0},
        ]
        totals = _performance_phase_totals(rows)
        self.assertEqual(totals["ttft_proxy_prompt_ms"], 300.75)
        self.assertEqual(totals["ttft_seconds"], 0.03)
        self.assertEqual(totals["prefill_seconds"], 0.30075)

    def test_phase_a_debug_log_unset_writes_nothing(self):
        from runtime import mimo_harness
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "debug.jsonl"
            previous = os.environ.pop("MIMO_PHASE_A_DEBUG_LOG", None)
            try:
                mimo_harness._write_phase_a_thinking_debug({"thinking_tokens": 3, "thinking_finished": True})
            finally:
                if previous is None:
                    os.environ.pop("MIMO_PHASE_A_DEBUG_LOG", None)
                else:
                    os.environ["MIMO_PHASE_A_DEBUG_LOG"] = previous
            self.assertFalse(path.exists())

    def test_phase_a_debug_log_records_only_thinking_fields(self):
        from runtime import mimo_harness
        from runtime.mimo_harness import build_receipt
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "debug.jsonl"
            previous = os.environ.get("MIMO_PHASE_A_DEBUG_LOG")
            os.environ["MIMO_PHASE_A_DEBUG_LOG"] = str(path)
            try:
                mimo_harness._write_phase_a_thinking_debug({
                    "thinking_tokens": 12,
                    "thinking_finished": False,
                    "reasoning_content": "hidden",
                })
                receipt = build_receipt(
                    type("Agent", (), {"model": type("Model", (), {"token_stats": None, "config": type("Config", (), {"model_name": "mimo"})()})(), "messages": []})(),
                    "DONE",
                    "ok",
                    task="task",
                    preflight=[],
                    generation={"temperature": 1.0, "max_tokens": 64, "stream": True},
                )
            finally:
                if previous is None:
                    os.environ.pop("MIMO_PHASE_A_DEBUG_LOG", None)
                else:
                    os.environ["MIMO_PHASE_A_DEBUG_LOG"] = previous
            lines = path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            self.assertEqual(json.loads(lines[0]), {"thinking_tokens": 12, "thinking_finished": False})
            self.assertNotIn("thinking_tokens", receipt)
            self.assertNotIn("thinking_finished", receipt)
