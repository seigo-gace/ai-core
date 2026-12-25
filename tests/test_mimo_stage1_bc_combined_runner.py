import copy
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from runtime.mimo_stage1_b13409_reasoning_budget_wire import T17E1_SAVED_VERBATIM_Q
from runtime.mimo_stage1_bc_combined_runner import (
    BcCombinedRefusedError,
    _BcCombinedGenerateEvidenceRecorder,
    _COMBINED_DISPOSABLE_HOST_PORT,
    _COMBINED_REASONING_BUDGET_TOKENS,
    _COMBINED_T19E1_DISPOSABLE_HOST_PORT,
    _COMBINED_T17E2_DISPOSABLE_HOST_PORT,
    _LEAD_AUTH_ENV,
    _LEAD_AUTH_ENV_T19E1,
    _LEAD_AUTH_ENV_T17E2,
    _T17E1_ITEM_ID,
    _T17E2_ITEM_ID,
    _T19E1_ITEM_ID,
    build_bc_combined_accuracy_http_request_body,
    create_bc_combined_http_generate,
    create_bc_combined_t19e1_http_generate,
    create_bc_combined_t17e2_http_generate,
    execute_bc_combined_t17e1,
    execute_bc_combined_t17e2,
    execute_bc_combined_t19e1,
    lead_bc_combined_authorized,
    lead_bc_combined_t19e1_authorized,
    lead_bc_combined_t17e2_authorized,
    orchestrate_bc_combined_live_two_pass,
    prepare_bc_combined_t17e1_dry_run,
    prepare_bc_combined_t19e1_dry_run,
    prepare_bc_combined_t17e2_dry_run,
    run_bc_combined_bounded_two_pass_with_injected_generate,
    run_bc_combined_t19e1_bounded_two_pass_with_injected_generate,
    run_bc_combined_t17e2_bounded_two_pass_with_injected_generate,
    unauthorized_bc_combined_refusal_receipt,
    unauthorized_bc_combined_t19e1_refusal_receipt,
    unauthorized_bc_combined_t17e2_refusal_receipt,
)
from runtime.mimo_stage1_given_input_accuracy_support import build_first_pass_messages
from runtime.mimo_stage1_dynamic_budget_measurement_runner import (
    _DISPOSABLE_IMAGE_PINNED,
    _HOST_CPUS_ALLOWED,
)
from runtime.mimo_stage1_gold_lock_given_input import (
    DEFAULT_GOLD_LOCK_PATH,
    DEFAULT_S12_RESULTS_DIR,
    load_gold_lock,
)


class BcCombinedDryRunTests(unittest.TestCase):
    @unittest.skipUnless(DEFAULT_GOLD_LOCK_PATH.is_file(), "gold lock fixture unavailable")
    def test_combined_dry_run_wires_1024_and_omits_cli_budget(self):
        plan = prepare_bc_combined_t17e1_dry_run(env={})
        self.assertEqual(plan["mode"], "dry_run")
        self.assertTrue(plan["b_c_connected"])
        self.assertFalse(plan["launch_performed"])
        self.assertFalse(plan["live_post_performed"])
        self.assertEqual(
            plan["wire_receipt"]["live_post_performed_authority"],
            "top_level_and_wire_receipt_must_match",
        )
        self.assertEqual(plan["live_post_performed"], plan["wire_receipt"]["live_post_performed"])
        self.assertFalse(plan["claimed_applied"])
        self.assertTrue(plan["cli_reasoning_budget_omitted"])
        self.assertEqual(plan["field_sent"], "reasoning_budget_tokens")
        self.assertEqual(plan["field_value"], 1024)
        self.assertEqual(plan["reasoning_budget_tokens"], 1024)
        self.assertEqual(plan["generate_call_count"], 0)
        body = plan["c_generate_http_body_preview"]
        self.assertEqual(body["reasoning_budget_tokens"], 1024)
        self.assertNotIn("reasoning_budget", body)
        argv = plan["disposable_server_argv"]
        self.assertNotIn("--reasoning-budget", argv)
        docker_preview = " ".join(plan["docker_run_argv_preview"])
        self.assertIn(_DISPOSABLE_IMAGE_PINNED, docker_preview)
        self.assertIn(f"--cpuset-cpus {_HOST_CPUS_ALLOWED}", docker_preview)
        self.assertIn(f"127.0.0.1:{_COMBINED_DISPOSABLE_HOST_PORT}:8080", docker_preview)
        self.assertNotIn("127.0.0.1:18710", docker_preview)
        self.assertNotIn("127.0.0.1:18420", docker_preview)
        self.assertEqual(plan["verbatim_question"], T17E1_SAVED_VERBATIM_Q)
        self.assertEqual(plan["item_id"], _T17E1_ITEM_ID)

    def test_adaptive_trace_dry_run_uses_same_disposable_argv_without_gold_grading(self):
        # Synthetic transport-only input, not a Gold item or grading substitute.
        with patch("runtime.mimo_stage1_bc_combined_runner._t17e2_gold_verbatim", return_value="Compare two conditions and explain the remaining work."), patch("runtime.mimo_stage1_bc_combined_runner._docker_run_disposable") as launch:
            fixed = prepare_bc_combined_t17e2_dry_run(env={}, adaptive_budget=False)
            adaptive = prepare_bc_combined_t17e2_dry_run(env={}, adaptive_budget=True)
            launch.assert_not_called()
        self.assertFalse(fixed["trace_logging"])
        self.assertNotIn("--log-verbosity", fixed["docker_run_argv_preview"])
        self.assertTrue(adaptive["trace_logging"])
        self.assertIn("--log-verbosity", adaptive["docker_run_argv_preview"])
        self.assertEqual(adaptive["docker_run_argv_preview"][-len(adaptive["docker_container_llama_argv"]):], adaptive["docker_container_llama_argv"])
        self.assertFalse(adaptive["launch_performed"])
        self.assertFalse(adaptive["live_post_performed"])
        self.assertFalse(adaptive["claimed_applied"])
        self.assertFalse(adaptive["stage1_complete"])

    def test_http_body_builder_rejects_legacy_field(self):
        messages = build_first_pass_messages("Q?")
        body = build_bc_combined_accuracy_http_request_body(messages)
        self.assertEqual(body["reasoning_budget_tokens"], _COMBINED_REASONING_BUDGET_TOKENS)
        self.assertNotIn("reasoning_budget", body)

    def test_unauthorized_refusal_receipt(self):
        refusal = unauthorized_bc_combined_refusal_receipt(env={})
        self.assertEqual(refusal["mode"], "refused")
        self.assertFalse(refusal["live_post_performed"])
        self.assertEqual(refusal["field_value"], 1024)
        self.assertTrue(refusal["cli_reasoning_budget_omitted"])
        self.assertFalse(lead_bc_combined_authorized({}))

    def test_execute_refuses_without_combined_auth_no_docker(self):
        with patch("runtime.mimo_stage1_bc_combined_runner._docker_rm") as mock_rm:
            with self.assertRaises(BcCombinedRefusedError):
                execute_bc_combined_t17e1(env={})
            mock_rm.assert_not_called()

    def test_create_http_generate_refused_without_combined_auth(self):
        with self.assertRaises(BcCombinedRefusedError):
            create_bc_combined_http_generate(
                "http://127.0.0.1:18421/v1/chat/completions",
                env={},
            )

    @unittest.skipUnless(DEFAULT_GOLD_LOCK_PATH.is_file(), "gold lock fixture unavailable")
    def test_t19e1_dry_run_wires_1024_from_gold_lock(self):
        gold_item = next(
            x for x in load_gold_lock()["included_items"] if x["id"] == _T19E1_ITEM_ID
        )
        plan = prepare_bc_combined_t19e1_dry_run(env={})
        self.assertEqual(plan["mode"], "dry_run")
        self.assertEqual(plan["item_id"], _T19E1_ITEM_ID)
        self.assertEqual(plan["verbatim_question"], gold_item["verbatim_q"])
        self.assertFalse(plan["live_post_performed"])
        self.assertTrue(plan["cli_reasoning_budget_omitted"])
        self.assertEqual(plan["field_sent"], "reasoning_budget_tokens")
        self.assertEqual(plan["field_value"], 1024)
        self.assertNotIn("--reasoning-budget", plan["disposable_server_argv"])
        preview = " ".join(plan["docker_run_argv_preview"])
        self.assertIn(f"127.0.0.1:{_COMBINED_T19E1_DISPOSABLE_HOST_PORT}:8080", preview)

    def test_t19e1_unauthorized_refusal_receipt(self):
        refusal = unauthorized_bc_combined_t19e1_refusal_receipt(env={})
        self.assertEqual(refusal["mode"], "refused")
        self.assertEqual(refusal["item_id"], _T19E1_ITEM_ID)
        self.assertFalse(refusal["live_post_performed"])
        self.assertFalse(lead_bc_combined_t19e1_authorized({}))

    def test_execute_t19e1_refuses_without_auth_no_docker(self):
        with patch("runtime.mimo_stage1_bc_combined_runner._docker_rm") as mock_rm:
            with self.assertRaises(BcCombinedRefusedError):
                execute_bc_combined_t19e1(env={})
            mock_rm.assert_not_called()

    def test_execute_t19e1_authorized_wires_live_orchestrator_no_real_docker(self):
        with tempfile.TemporaryDirectory() as tmp:
            evidence = Path(tmp)
            plan = prepare_bc_combined_t19e1_dry_run(env={_LEAD_AUTH_ENV_T19E1: "1"})
            scripted_contents = ["42 apples remain.", "VERDICT: NO_CONTRADICTION"]
            post_idx = [0]

            def fake_docker_cmd(argv, capture_output=True, text=True, check=False):
                return subprocess.CompletedProcess(argv, 0, "cid", "")

            def fake_http_post(_url: str, body: dict, _timeout: float):
                self.assertEqual(body["reasoning_budget_tokens"], 1024)
                content = scripted_contents[post_idx[0]]
                post_idx[0] += 1
                completion = _fake_completion(content)
                return 200, completion, 0.01

            def fake_http_get(_url: str, _timeout: float):
                return 200, "ok"

            with patch("runtime.mimo_stage1_bc_combined_runner._docker_rm"):
                receipt = execute_bc_combined_t19e1(
                    env={_LEAD_AUTH_ENV_T19E1: "1"},
                    evidence_dir=evidence,
                    docker_cmd_runner=fake_docker_cmd,
                    http_post_fn=fake_http_post,
                    http_get_fn=fake_http_get,
                )
            self.assertEqual(receipt["mode"], "live")
            self.assertEqual(receipt["item_id"], _T19E1_ITEM_ID)
            self.assertTrue(receipt["live_post_performed"])
            self.assertTrue(receipt["docker_invoked"])

    @unittest.skipUnless(DEFAULT_GOLD_LOCK_PATH.is_file(), "gold lock fixture unavailable")
    def test_t17e2_dry_run_wires_1024_from_gold_lock(self):
        gold_item = next(
            x for x in load_gold_lock()["included_items"] if x["id"] == _T17E2_ITEM_ID
        )
        plan = prepare_bc_combined_t17e2_dry_run(env={})
        self.assertEqual(plan["mode"], "dry_run")
        self.assertEqual(plan["item_id"], _T17E2_ITEM_ID)
        self.assertEqual(plan["verbatim_question"], gold_item["verbatim_q"])
        self.assertFalse(plan["live_post_performed"])
        self.assertTrue(plan["cli_reasoning_budget_omitted"])
        self.assertEqual(plan["field_sent"], "reasoning_budget_tokens")
        self.assertEqual(plan["field_value"], 1024)
        self.assertNotIn("--reasoning-budget", plan["disposable_server_argv"])
        preview = " ".join(plan["docker_run_argv_preview"])
        self.assertIn(f"127.0.0.1:{_COMBINED_T17E2_DISPOSABLE_HOST_PORT}:8080", preview)
        self.assertIn("mimo-bench-stage1-bc-combined-t17e2", preview)

    @unittest.skipUnless(DEFAULT_GOLD_LOCK_PATH.is_file(), "gold lock fixture unavailable")
    def test_t17e2_adaptive_plan_uses_existing_difficulty_planner(self):
        plan = prepare_bc_combined_t17e2_dry_run(env={}, adaptive_budget=True)
        self.assertTrue(plan["adaptive_budget_enabled"])
        self.assertEqual(plan["adaptive_budget_plan"]["budget_source"], "difficulty_dependent_dynamic")
        self.assertEqual(plan["reasoning_budget_tokens"], 512)
        self.assertEqual(plan["c_generate_http_body_preview"]["reasoning_budget_tokens"], 512)
        self.assertFalse(plan["claimed_applied"])
        self.assertIn("--log-verbosity", plan["docker_run_argv_preview"])
        self.assertIn("--log-verbosity", plan["docker_container_llama_argv"])

    def test_t17e2_unauthorized_refusal_receipt(self):
        refusal = unauthorized_bc_combined_t17e2_refusal_receipt(env={})
        self.assertEqual(refusal["mode"], "refused")
        self.assertEqual(refusal["item_id"], _T17E2_ITEM_ID)
        self.assertFalse(refusal["live_post_performed"])
        self.assertFalse(lead_bc_combined_t17e2_authorized({}))
        self.assertEqual(
            refusal["lead_authorization_required_env"],
            "MIMO_STAGE1_BC_COMBINED_T17E2_LEAD_AUTHORIZED",
        )

    def test_execute_t17e2_refuses_without_auth_no_docker(self):
        with patch("runtime.mimo_stage1_bc_combined_runner._docker_rm") as mock_rm:
            with self.assertRaises(BcCombinedRefusedError) as ctx:
                execute_bc_combined_t17e2(env={})
            self.assertIn("MIMO_STAGE1_BC_COMBINED_T17E2_LEAD_AUTHORIZED", str(ctx.exception))
            mock_rm.assert_not_called()

    def test_execute_t17e2_authorized_wires_live_orchestrator_no_real_docker(self):
        with tempfile.TemporaryDirectory() as tmp:
            evidence = Path(tmp)
            scripted_contents = [
                "27/AB",
                "VERDICT: NO_CONTRADICTION",
                "The answer is (A) AB/2700.",
            ]
            post_idx = [0]

            def fake_docker_cmd(argv, capture_output=True, text=True, check=False):
                return subprocess.CompletedProcess(argv, 0, "cid", "")

            def fake_http_post(_url: str, body: dict, _timeout: float):
                self.assertEqual(body["reasoning_budget_tokens"], 1024)
                self.assertNotIn("reasoning_budget", body)
                content = scripted_contents[post_idx[0]]
                post_idx[0] += 1
                completion = _fake_completion(content)
                return 200, completion, 0.01

            def fake_http_get(_url: str, _timeout: float):
                return 200, "ok"

            with patch("runtime.mimo_stage1_bc_combined_runner._docker_rm"):
                receipt = execute_bc_combined_t17e2(
                    env={_LEAD_AUTH_ENV_T17E2: "1"},
                    evidence_dir=evidence,
                    docker_cmd_runner=fake_docker_cmd,
                    http_post_fn=fake_http_post,
                    http_get_fn=fake_http_get,
                )
            self.assertEqual(receipt["mode"], "live")
            self.assertEqual(receipt["item_id"], _T17E2_ITEM_ID)
            self.assertTrue(receipt["live_post_performed"])
            self.assertTrue(receipt["docker_invoked"])
            self.assertEqual(receipt["generate_call_count"], 3)
            self.assertTrue((evidence / "response_generate_3.json").is_file())


@unittest.skipUnless(
    DEFAULT_GOLD_LOCK_PATH.is_file() and DEFAULT_S12_RESULTS_DIR.is_dir(),
    "gold lock / S1-2 artifacts missing",
)
class BcCombinedInjectedGenerateTests(unittest.TestCase):
    def test_skip_path_records_generate_count_and_budget_on_posts(self):
        bodies: list[dict] = []
        scripted = ["Answer (D) $97", "VERDICT: NO_CONTRADICTION"]
        idx = [0]

        def counting_transport(_url: str, body: dict) -> dict:
            self.assertEqual(body["reasoning_budget_tokens"], 1024)
            self.assertNotIn("reasoning_budget", body)
            bodies.append(copy.deepcopy(body))
            content = scripted[min(idx[0], len(scripted) - 1)]
            idx[0] += 1
            return {"choices": [{"message": {"content": content}}]}

        gen = create_bc_combined_http_generate(
            "http://127.0.0.1:18421/v1/chat/completions",
            env={_LEAD_AUTH_ENV: "1"},
            transport=counting_transport,
        )
        receipt = run_bc_combined_bounded_two_pass_with_injected_generate(
            generate=gen,
            env={_LEAD_AUTH_ENV: "1"},
        )
        self.assertFalse(receipt["self_check_skipped"])
        self.assertEqual(receipt["generate_call_count"], 2)
        self.assertEqual(len(bodies), 2)
        self.assertEqual(receipt["field_value"], 1024)
        self.assertFalse(receipt["claimed_applied"])
        self.assertFalse(receipt["live_post_performed"])
        self.assertFalse(receipt["docker_invoked"])
        self.assertFalse(receipt["wire_receipt"]["live_post_performed"])

    def test_insufficient_first_answer_three_posts_with_1024(self):
        bodies: list[dict] = []
        scripted = [
            "Answer (B) $97",
            "VERDICT: NO_CONTRADICTION",
            "Answer (D) $97",
        ]
        idx = [0]

        def transport(_url: str, body: dict) -> dict:
            content = scripted[idx[0]]
            idx[0] += 1
            bodies.append(copy.deepcopy(body))
            return {"choices": [{"message": {"content": content}}]}

        gen = create_bc_combined_http_generate(
            "http://127.0.0.1:18421/v1/chat/completions",
            env={_LEAD_AUTH_ENV: "1"},
            transport=transport,
        )
        receipt = run_bc_combined_bounded_two_pass_with_injected_generate(
            generate=gen,
            env={_LEAD_AUTH_ENV: "1"},
        )
        self.assertFalse(receipt["self_check_skipped"])
        self.assertEqual(receipt["generate_call_count"], 3)
        self.assertEqual(len(bodies), 3)
        for body in bodies:
            self.assertEqual(body["reasoning_budget_tokens"], 1024)
            self.assertNotIn("reasoning_budget", body)
        self.assertFalse(receipt["wire_receipt"]["live_post_performed"])

    def test_t19e1_injected_generate_always_self_check_two_posts(self):
        bodies: list[dict] = []
        scripted = [
            "42+7=49 apples. Nine students wanted fruit, so 40 extra apples remain.",
            "VERDICT: NO_CONTRADICTION",
        ]
        idx = [0]

        def transport(_url: str, body: dict) -> dict:
            self.assertEqual(body["reasoning_budget_tokens"], 1024)
            bodies.append(copy.deepcopy(body))
            content = scripted[idx[0]]
            idx[0] += 1
            return {"choices": [{"message": {"content": content}}]}

        gen = create_bc_combined_t19e1_http_generate(
            f"http://127.0.0.1:{_COMBINED_T19E1_DISPOSABLE_HOST_PORT}/v1/chat/completions",
            env={_LEAD_AUTH_ENV_T19E1: "1"},
            transport=transport,
        )
        receipt = run_bc_combined_t19e1_bounded_two_pass_with_injected_generate(
            generate=gen,
            env={_LEAD_AUTH_ENV_T19E1: "1"},
        )
        self.assertEqual(receipt["item_id"], _T19E1_ITEM_ID)
        self.assertFalse(receipt["self_check_skipped"])
        self.assertEqual(receipt["generate_call_count"], 2)
        self.assertFalse(receipt["live_post_performed"])
        self.assertTrue(receipt["cli_reasoning_budget_omitted"])

    def test_t17e2_injected_insufficient_first_answer_three_posts(self):
        bodies: list[dict] = []
        scripted = [
            "27/AB",
            "VERDICT: NO_CONTRADICTION",
            "The answer is (A) AB/2700.",
        ]
        idx = [0]

        def transport(_url: str, body: dict) -> dict:
            self.assertEqual(body["reasoning_budget_tokens"], 1024)
            bodies.append(copy.deepcopy(body))
            content = scripted[idx[0]]
            idx[0] += 1
            return {"choices": [{"message": {"content": content}}]}

        gen = create_bc_combined_t17e2_http_generate(
            f"http://127.0.0.1:{_COMBINED_T17E2_DISPOSABLE_HOST_PORT}/v1/chat/completions",
            env={_LEAD_AUTH_ENV_T17E2: "1"},
            transport=transport,
        )
        receipt = run_bc_combined_t17e2_bounded_two_pass_with_injected_generate(
            generate=gen,
            env={_LEAD_AUTH_ENV_T17E2: "1"},
        )
        self.assertEqual(receipt["item_id"], _T17E2_ITEM_ID)
        self.assertFalse(receipt["self_check_skipped"])
        self.assertEqual(receipt["generate_call_count"], 3)
        self.assertEqual(len(bodies), 3)
        self.assertFalse(receipt["live_post_performed"])


def _fake_completion(content: str, *, reasoning: str = "chain") -> dict:
    return {
        "choices": [
            {
                "message": {"content": content, "reasoning_content": reasoning},
                "finish_reason": "stop",
            }
        ],
        "usage": {"completion_tokens": 17, "prompt_tokens": 9},
    }


def _fake_completion_b13409_absent_thinking(content: str) -> dict:
    """Mirrors b13409 live: no reasoning_content, no usage reasoning/thinking token fields."""
    return {
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
        "usage": {
            "completion_tokens": 107,
            "prompt_tokens": 9,
            "total_tokens": 116,
        },
    }


@unittest.skipUnless(
    DEFAULT_GOLD_LOCK_PATH.is_file() and DEFAULT_S12_RESULTS_DIR.is_dir(),
    "gold lock / S1-2 artifacts missing",
)
class BcCombinedInjectedEvidenceTests(unittest.TestCase):
    def test_injected_http_evidence_persists_responses_and_observables(self):
        with tempfile.TemporaryDirectory() as tmp:
            evidence = Path(tmp)
            recorder = _BcCombinedGenerateEvidenceRecorder(evidence)
            scripted = [
                _fake_completion("Answer (D) $97"),
                _fake_completion("VERDICT: NO_CONTRADICTION"),
            ]

            def transport(_url: str, body: dict) -> dict:
                self.assertEqual(body["reasoning_budget_tokens"], 1024)
                return scripted.pop(0)

            gen = create_bc_combined_http_generate(
                "http://127.0.0.1:18421/v1/chat/completions",
                env={_LEAD_AUTH_ENV: "1"},
                transport=transport,
                evidence_recorder=recorder,
            )
            receipt = run_bc_combined_bounded_two_pass_with_injected_generate(
                generate=gen,
                env={_LEAD_AUTH_ENV: "1"},
                evidence_recorder=recorder,
            )
            self.assertFalse(receipt["claimed_applied"])
            self.assertFalse(receipt["live_post_performed"])
            self.assertFalse(receipt["wire_receipt"]["live_post_performed"])
            response_path = evidence / "response_generate_1.json"
            self.assertTrue(response_path.is_file())
            stored = json.loads(response_path.read_text(encoding="utf-8"))
            self.assertEqual(stored["choices"][0]["message"]["content"], "Answer (D) $97")
            row = receipt["per_post_observables"][0]
            obs = row["observables"]
            self.assertEqual(obs["finish_reason"], "stop")
            self.assertTrue(obs["reasoning_content_present"])
            self.assertEqual(obs["reasoning_content_chars"], len("chain"))
            self.assertEqual(obs["completion_tokens"], 17)
            self.assertEqual(obs["reasoning_budget_tokens_sent"], 1024)
            self.assertIsNone(obs["thinking_tokens"])
            self.assertEqual(obs["thinking_tokens_status"], "ABSENT_NOT_INVENTED")
            self.assertIn("completion_tokens", obs["usage_keys_present"])
            self.assertEqual(row["response_generate_json"], "response_generate_1.json")
            self.assertEqual(
                row["completion_original"]["choices"][0]["message"]["content"],
                "Answer (D) $97",
            )
            saved_receipt = json.loads((evidence / "receipt.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_receipt["per_post_observables"][0]["completion_original"], row["completion_original"])
            artifacts = json.loads((evidence / "two_pass_artifacts.json").read_text(encoding="utf-8"))
            self.assertEqual(artifacts["first_answer"], "Answer (D) $97")
            self.assertEqual(artifacts["generate_call_count"], 2)
            self.assertFalse(artifacts["self_check_skipped"])
            self.assertTrue(artifacts["first_pass_thinking_happened"])
            bodies = json.loads((evidence / "posted_bodies.json").read_text(encoding="utf-8"))["bodies"]
            self.assertEqual(len(bodies), 2)
            self.assertEqual(bodies[0]["reasoning_budget_tokens"], 1024)

    def test_orchestrate_fake_docker_http_writes_generate_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            evidence = Path(tmp)
            plan = prepare_bc_combined_t17e1_dry_run(env={_LEAD_AUTH_ENV: "1"})
            scripted_contents = ["Answer (D) $97", "VERDICT: NO_CONTRADICTION"]
            post_idx = [0]

            def fake_docker_cmd(argv, capture_output=True, text=True, check=False):
                return subprocess.CompletedProcess(argv, 0, "cid", "")

            def fake_http_post(_url: str, body: dict, _timeout: float):
                self.assertEqual(body["reasoning_budget_tokens"], 1024)
                content = scripted_contents[post_idx[0]]
                post_idx[0] += 1
                completion = _fake_completion(content)
                return 200, completion, 0.01

            def fake_http_get(_url: str, _timeout: float):
                return 200, "ok"

            receipt = orchestrate_bc_combined_live_two_pass(
                plan,
                evidence_dir=evidence,
                docker_cmd_runner=fake_docker_cmd,
                http_post_fn=fake_http_post,
                http_get_fn=fake_http_get,
            )
            self.assertFalse(receipt["claimed_applied"])
            self.assertTrue(receipt["live_post_performed"])
            self.assertTrue(receipt["wire_receipt"]["live_post_performed"])
            self.assertEqual(receipt["posted_generate_call_count"], 2)
            self.assertFalse(receipt["self_check_skipped"])
            self.assertTrue(receipt["first_pass_thinking_happened"])
            self.assertTrue((evidence / "response_generate_1.json").is_file())
            obs = receipt["per_post_observables"][0]["observables"]
            self.assertEqual(obs["finish_reason"], "stop")
            self.assertTrue(obs["reasoning_content_present"])
            self.assertGreater(obs["reasoning_content_chars"], 0)
            self.assertEqual(obs["reasoning_budget_tokens_sent"], 1024)
            self.assertTrue((evidence / "receipt.json").is_file())

    def test_injected_evidence_records_absent_thinking_not_invented(self):
        with tempfile.TemporaryDirectory() as tmp:
            evidence = Path(tmp)
            recorder = _BcCombinedGenerateEvidenceRecorder(evidence)

            scripted = ["Answer (D) $97", "VERDICT: NO_CONTRADICTION"]
            idx = [0]

            def transport(_url: str, body: dict) -> dict:
                content = scripted[min(idx[0], len(scripted) - 1)]
                idx[0] += 1
                return _fake_completion_b13409_absent_thinking(content)

            gen = create_bc_combined_http_generate(
                "http://127.0.0.1:18421/v1/chat/completions",
                env={_LEAD_AUTH_ENV: "1"},
                transport=transport,
                evidence_recorder=recorder,
            )
            receipt = run_bc_combined_bounded_two_pass_with_injected_generate(
                generate=gen,
                env={_LEAD_AUTH_ENV: "1"},
                evidence_recorder=recorder,
            )
            obs = receipt["per_post_observables"][0]["observables"]
            self.assertFalse(obs["reasoning_content_present"])
            self.assertEqual(obs["reasoning_content_chars"], 0)
            self.assertEqual(obs["completion_tokens"], 107)
            self.assertIsNone(obs["thinking_tokens"])
            self.assertEqual(obs["thinking_tokens_status"], "ABSENT_NOT_INVENTED")

    def test_usage_reasoning_tokens_recorded_when_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            evidence = Path(tmp)
            recorder = _BcCombinedGenerateEvidenceRecorder(evidence)

            scripted = ["Answer (D) $97", "VERDICT: NO_CONTRADICTION"]
            idx = [0]

            def transport(_url: str, _body: dict) -> dict:
                content = scripted[min(idx[0], len(scripted) - 1)]
                idx[0] += 1
                completion = _fake_completion_b13409_absent_thinking(content)
                completion["usage"]["reasoning_tokens"] = 55
                return completion

            gen = create_bc_combined_http_generate(
                "http://127.0.0.1:18421/v1/chat/completions",
                env={_LEAD_AUTH_ENV: "1"},
                transport=transport,
                evidence_recorder=recorder,
            )
            receipt = run_bc_combined_bounded_two_pass_with_injected_generate(
                generate=gen,
                env={_LEAD_AUTH_ENV: "1"},
                evidence_recorder=recorder,
            )
            obs = receipt["per_post_observables"][0]["observables"]
            self.assertEqual(obs["thinking_tokens"], 55)
            self.assertNotIn("thinking_tokens_status", obs)


class BcCombinedFirstPassProbeTests(unittest.TestCase):
    """Actual loopback BC fixture; no Docker, model, or original Gold data."""
    def setUp(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading
        self.responses=[]; self.posts=[]
        outer=self
        class Backend(BaseHTTPRequestHandler):
            def log_message(self,*_):pass
            def do_POST(self):
                outer.posts.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                raw=json.dumps(outer.responses.pop(0)).encode()
                self.send_response(200);self.send_header("Content-Type","application/json")
                self.send_header("Content-Length",str(len(raw)));self.end_headers();self.wfile.write(raw)
        server=ThreadingHTTPServer(("127.0.0.1",0),Backend)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        self.addCleanup(thread.join,2);self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        self.url=f"http://127.0.0.1:{server.server_port}/v1/chat/completions"

    def creators(self):
        return ((create_bc_combined_http_generate,_LEAD_AUTH_ENV),
                (create_bc_combined_t19e1_http_generate,_LEAD_AUTH_ENV_T19E1),
                (create_bc_combined_t17e2_http_generate,_LEAD_AUTH_ENV_T17E2))

    def response(self, content="4", *, finish="stop", reasoning="PRIVATE_REASONING_FIXTURE", extra=None):
        message={"content":content,**(extra or {})}
        if reasoning is not None:message["reasoning_content"]=reasoning
        return {"choices":[{"message":message,"finish_reason":finish}], "usage":{"reasoning_tokens":11}}

    def run_turn(self, generate, response, *, question="What is 2+2? Answer briefly.", independent=False):
        from runtime.mimo_stage1_given_input_accuracy_support import run_bounded_two_pass
        start=len(self.posts)
        self.responses=[response]
        if independent:self.responses.append(self.response("INDEPENDENT_ANSWER: 4\nINDEPENDENT_STATUS: PASS",reasoning=None))
        self.responses.extend([self.response("VERDICT: NO_CONTRADICTION",reasoning=None),self.response("4",reasoning=None)])
        result=run_bounded_two_pass(question,generate=generate,independent_cove=independent)
        return result.to_receipt(),self.posts[start:]

    def test_truncated_malformed_and_tool_response_never_skip_across_three_creators(self):
        for create,env in self.creators():
            for bad in (self.response(finish="length"),self.response(finish=None),self.response(reasoning={"not":"text"}),
                        self.response(reasoning=" "),self.response(extra={"tool_calls":[{}]}),self.response(extra={"function_call":{}}),
                        {"choices":[self.response()["choices"][0],self.response("5")["choices"][0]]},
                        {**self.response(),"error":{"code":"FIXTURE"}},self.response(reasoning=None)):
                with self.subTest(creator=create.__name__,bad=bad):
                    gen=create(self.url,env={env:"1"})
                    receipt,posts=self.run_turn(gen,bad)
                    self.assertGreaterEqual(len(posts),2)
                    self.assertFalse(receipt["self_check_skipped"])
                    self.assertFalse(receipt["first_pass_thinking_happened"])

    def test_same_callback_valid_then_unknown_does_not_reuse_stale_reasoning(self):
        for create,env in self.creators():
            with self.subTest(creator=create.__name__):
                gen=create(self.url,env={env:"1"})
                receipt,posts=self.run_turn(gen,self.response())
                self.assertEqual(len(posts),1)
                self.assertTrue(receipt["self_check_skipped"])
                self.assertNotIn("PRIVATE_REASONING_FIXTURE",json.dumps(receipt))
                receipt,posts=self.run_turn(gen,self.response(reasoning=None))
                self.assertGreaterEqual(len(posts),2)
                self.assertFalse(receipt["first_pass_thinking_happened"])
                self.assertFalse(receipt["self_check_skipped"])

    def test_one_shot_probe_and_non_first_turn_are_not_eligible(self):
        for create,env in self.creators():
            with self.subTest(creator=create.__name__):
                gen=create(self.url,env={env:"1"})
                self.responses=[self.response(), self.response()]
                gen(build_first_pass_messages("What is 2+2? Answer briefly."))
                self.assertEqual(gen.probe_last_first_pass_thinking(),(True,len("PRIVATE_REASONING_FIXTURE")))
                self.assertIsNone(gen.probe_last_first_pass_thinking())
                gen([{"role":"system","content":"sys"},{"role":"user","content":"Self-check pass only."}])
                self.assertIsNone(gen.probe_last_first_pass_thinking())

    def test_explicit_cove_complex_and_visible_issue_are_not_skipped(self):
        for create,env in self.creators():
            for question,answer,independent in (("What is 2+2? Answer briefly.","4",True),
                 ("What was his wage on the 8th day? Answer Choices: (A) $83 (B) $92 (C) $90 (D) $97 (E) $104","(D) $97",False),
                 ("How many legs on one dog? Plain text only.","unknown",False)):
                with self.subTest(creator=create.__name__,question=question,independent=independent):
                    receipt,posts=self.run_turn(create(self.url,env={env:"1"}),self.response(answer),question=question,independent=independent)
                    self.assertFalse(receipt["self_check_skipped"])
                    self.assertGreaterEqual(len(posts),3 if independent else 2)
                    if independent:self.assertTrue(receipt["cove_independence"]["used"])


if __name__ == "__main__":
    unittest.main()
