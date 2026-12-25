import json
import subprocess
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from typing import Any
from unittest.mock import patch

from runtime.mimo_stage1_dynamic_budget_measurement_runner import (
    MeasurementRefusedError,
    _B13409_IMAGE_DIGEST,
    _DISPOSABLE_IMAGE_PINNED,
    _HOST_CPUS_ALLOWED,
    _docker_logs,
    _docker_run_disposable,
    _preview_docker_run_argv,
    _LEAD_AUTH_ENV,
    build_measurement_http_request_body,
    build_verbatim_only_chat_messages,
    execute_dynamic_budget_measurement,
    execute_per_request_reasoning_budget_token_check,
    lead_measurement_authorized,
    prepare_per_request_reasoning_budget_token_check_dry_run,
    orchestrate_live_dynamic_budget_measurement,
    prepare_dynamic_budget_measurement_dry_run,
    prompt_leaks_gold_metadata,
)
from runtime.mimo_stage1_given_input_disposable_wire import DEFAULT_GIVEN_INPUT_PLANNING_MAX_TOKENS


class DynamicBudgetMeasurementRunnerTests(unittest.TestCase):
    def test_trace_preview_and_run_match_via_injected_runner(self):
        plan = prepare_per_request_reasoning_budget_token_check_dry_run(env={})
        argv = plan["disposable_server_argv"]
        seen = []
        def runner(command, **kwargs):
            seen.append(command)
            return subprocess.CompletedProcess(command, 0, "cid", "")
        for enabled in (False, True):
            preview = _preview_docker_run_argv(container_name="mimo-bench-test", host_port=18423, llama_server_argv=argv, trace_logging=enabled)
            receipt = _docker_run_disposable(container_name="mimo-bench-test", host_port=18423, server_argv=argv, docker_cmd_runner=runner, trace_logging=enabled)
            self.assertEqual(receipt["argv"], preview)
            self.assertEqual(seen[-1], preview)
            self.assertEqual("--log-verbosity" in preview, enabled)
            self.assertNotIn("--reasoning-budget", preview)
            if enabled:
                self.assertEqual(preview[preview.index("--log-verbosity")+1], "4")

    def test_docker_logs_use_guarded_runner_and_fail_closed(self):
        seen = []
        def runner(command, **kwargs):
            seen.append(command)
            return subprocess.CompletedProcess(command, 0, "stdout trace", "stderr trace")
        self.assertEqual(_docker_logs("mimo-bench-test", runner), "stdout trace\nstderr trace")
        self.assertEqual(seen, [["docker", "logs", "mimo-bench-test"]])
        with self.assertRaises(MeasurementRefusedError):
            _docker_logs("ai-mimo9b", runner)
        self.assertEqual(len(seen), 1)
        with self.assertRaisesRegex(RuntimeError, "trace collection failed"):
            _docker_logs("mimo-bench-test", lambda command, **kw: subprocess.CompletedProcess(command, 1, "", "raw error"))

    def test_default_planning_max_tokens_is_1024(self):
        self.assertEqual(DEFAULT_GIVEN_INPUT_PLANNING_MAX_TOKENS, 1024)
        gold_path = Path(
            "/home/admin1/mimo-phase-b-20261217/bench/stage1_published_appendix_gold_lock.json"
        )
        if not gold_path.is_file():
            self.skipTest("gold lock fixture unavailable on this host")
        questions = [item["verbatim_q"] for item in json.loads(gold_path.read_text())["included_items"]]
        from runtime.mimo_stage1_given_input_disposable_wire import (
            build_stage1_given_input_disposable_path_receipt,
        )

        receipt = build_stage1_given_input_disposable_path_receipt(
            verbatim_questions=questions,
            enable_thinking=True,
        )
        self.assertEqual(receipt["planning_completion_max_tokens"], 1024)
        self.assertEqual(
            receipt["items"][0]["thinking_budget_plan"]["completion_max_tokens"],
            1024,
        )
        budgets = Counter(
            row["server_cli_reasoning_budget_intent"]
            for row in receipt["per_item_server_restart_schedule"]["items"]
        )
        self.assertEqual(dict(budgets), {128: 1, 320: 9, 512: 6})

    def test_dry_run_without_authorization(self):
        plan = prepare_dynamic_budget_measurement_dry_run(env={})
        self.assertFalse(plan["launch_performed"])
        self.assertFalse(plan["lead_authorization_present"])
        self.assertEqual(plan["mode"], "dry_run")
        self.assertEqual(plan["runtime"]["planning_completion_max_tokens"], 1024)
        self.assertTrue(plan["forbidden"]["per_request_reasoning_budget"])

    def test_execute_refuses_without_lead_authorization(self):
        with patch(
            "runtime.mimo_stage1_dynamic_budget_measurement_runner._run_docker_cmd"
        ) as mock_docker:
            with self.assertRaises(MeasurementRefusedError):
                execute_dynamic_budget_measurement(env={})
            mock_docker.assert_not_called()
        self.assertFalse(lead_measurement_authorized({}))

    def test_per_request_execute_refuses_without_lead_authorization(self):
        with patch(
            "runtime.mimo_stage1_dynamic_budget_measurement_runner._run_docker_cmd"
        ) as mock_docker:
            with self.assertRaises(MeasurementRefusedError):
                execute_per_request_reasoning_budget_token_check(env={})
            mock_docker.assert_not_called()

    def test_per_request_dry_run_docker_argv_includes_bench_host_port(self):
        plan = prepare_per_request_reasoning_budget_token_check_dry_run(env={})
        self.assertFalse(plan["launch_performed"])
        self.assertTrue(plan["cli_reasoning_budget_omitted"])
        joined = " ".join(plan["docker_run_argv_preview"])
        self.assertIn(_DISPOSABLE_IMAGE_PINNED, joined)
        self.assertIn(f"--cpuset-cpus {_HOST_CPUS_ALLOWED}", joined)
        self.assertIn("127.0.0.1:18710:8080", joined)
        self.assertIn("-a bench", joined)
        self.assertIn("--host 0.0.0.0 --port 8080", joined)
        self.assertNotIn("--reasoning-budget", joined)
        for probe in plan["http_probes"]:
            self.assertIn(
                probe["reasoning_budget_tokens"], (1024, 128)
            )
            self.assertNotIn("reasoning_budget", probe["http_request_body"])
        self.assertFalse(plan["claimed_applied"])

    def test_authorized_execute_uses_injected_docker_without_subprocess(self):
        gold_path = Path(
            "/home/admin1/mimo-phase-b-20261217/bench/stage1_published_appendix_gold_lock.json"
        )
        if not gold_path.is_file():
            self.skipTest("gold lock fixture unavailable on this host")

        run_argv_seen: list[list[str]] = []

        def fake_docker(argv, **kwargs):
            if len(argv) >= 2 and argv[0] == "docker" and argv[1] == "run":
                run_argv_seen.append(list(argv))
                joined = " ".join(argv)
                self.assertIn(_DISPOSABLE_IMAGE_PINNED, argv)
                self.assertIn(f"--cpuset-cpus {_HOST_CPUS_ALLOWED}", joined)
                self.assertIn("--host 0.0.0.0 --port 8080", joined)
                self.assertNotIn("ai-mimo9b", joined)
            return subprocess.CompletedProcess(argv, 0, stdout="cid\n", stderr="")

        posted_urls: list[str] = []

        def fake_http(url, body, timeout):
            posted_urls.append(url)
            self.assertTrue(url.endswith("/v1/chat/completions"))
            self.assertEqual(body["model"], "bench")
            self.assertNotIn("reasoning_budget", body)
            return 200, {
                "choices": [{"message": {"content": "answer"}}],
                "usage": {"completion_tokens": 3, "prompt_tokens": 10},
            }, 0.2

        def fake_get(url, timeout):
            return 200, '{"status":"ok"}'

        with patch(
            "runtime.mimo_stage1_dynamic_budget_measurement_runner.subprocess.run"
        ) as real_subprocess_run:
            with tempfile.TemporaryDirectory() as tmp:
                result = execute_dynamic_budget_measurement(
                    gold_lock_path=gold_path,
                    env={_LEAD_AUTH_ENV: "authorized"},
                    evidence_dir=Path(tmp),
                    docker_cmd_runner=fake_docker,
                    http_post_fn=fake_http,
                    http_get_fn=fake_get,
                )
            real_subprocess_run.assert_not_called()
        self.assertTrue(result["launch_performed"])
        self.assertGreater(result["docker_invocations"], 0)
        self.assertTrue(all(u.endswith("/v1/chat/completions") for u in posted_urls))
        self.assertGreater(len(run_argv_seen), 0)

    def test_verbatim_prompt_has_no_gold_leakage(self):
        gold_path = Path(
            "/home/admin1/mimo-phase-b-20261217/bench/stage1_published_appendix_gold_lock.json"
        )
        if not gold_path.is_file():
            self.skipTest("gold lock fixture unavailable on this host")
        plan = prepare_dynamic_budget_measurement_dry_run(gold_lock_path=gold_path, env={})
        for row in plan["item_runs"]:
            messages = row["http_request_preview"]["messages"]
            self.assertFalse(
                prompt_leaks_gold_metadata(item_id=row["item_id"], prompt_messages=messages, gold_lock_path=gold_path)
            )
            self.assertNotIn("reasoning_budget", row["http_request_preview"])

    def test_http_request_aligned_with_stage1_core_fields(self):
        body = build_measurement_http_request_body(
            verbatim_question="How many bales did he store?",
            enable_thinking=True,
        )
        self.assertEqual(body["model"], "bench")
        self.assertEqual(body["max_tokens"], 1024)
        self.assertEqual(body["temperature"], 0.4)
        self.assertEqual(body["seed"], 1)
        self.assertFalse(body["stream"])
        self.assertTrue(body["chat_template_kwargs"]["enable_thinking"])
        self.assertTrue(body["cache_prompt"])
        self.assertNotIn("reasoning_budget", body)
        self.assertEqual(build_verbatim_only_chat_messages("Q")[0]["content"], "Q")

    def test_orchestrate_live_single_item_with_mocks(self):
        plan = prepare_dynamic_budget_measurement_dry_run(env={})
        plan = dict(plan)
        plan["item_runs"] = [plan["item_runs"][0]]

        captured: dict[str, Any] = {"urls": [], "docker_argv": None}

        def fake_docker(argv, **kwargs):
            if len(argv) >= 2 and argv[0] == "docker" and argv[1] == "run":
                captured["docker_argv"] = list(argv)
            return subprocess.CompletedProcess(argv, 0, stdout="cid\n", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            result = orchestrate_live_dynamic_budget_measurement(
                plan,
                evidence_dir=Path(tmp),
                docker_cmd_runner=fake_docker,
                http_post_fn=lambda url, body, timeout: (
                    captured["urls"].append(url),
                    (
                        200,
                        {"choices": [{"message": {"content": "540"}}], "usage": {}},
                        0.1,
                    ),
                )[1],
                http_get_fn=lambda url, timeout: (200, "ok"),
            )
        self.assertTrue(result["launch_performed"])
        self.assertEqual(len(result["item_results"]), 1)
        self.assertEqual(captured["urls"][0], "http://127.0.0.1:18710/v1/chat/completions")
        argv = captured["docker_argv"] or []
        self.assertIn(_DISPOSABLE_IMAGE_PINNED, argv)
        self.assertIn("--host", argv)
        self.assertIn("0.0.0.0", argv)
        self.assertIn("8080", argv)
        self.assertIn(_B13409_IMAGE_DIGEST, _DISPOSABLE_IMAGE_PINNED)


if __name__ == "__main__":
    unittest.main()