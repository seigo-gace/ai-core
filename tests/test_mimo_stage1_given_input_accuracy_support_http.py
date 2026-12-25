import copy
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from runtime.mimo_stage1_given_input_accuracy_support import (
    _VERDICT_NO,
    build_first_pass_messages,
)
from runtime.mimo_stage1_given_input_accuracy_support_http import (
    _HTTP_TIMEOUT_SECONDS,
    _LEAD_AUTH_ENV,
    AccuracySupportRunRefusedError,
    build_accuracy_support_http_request_body,
    create_accuracy_support_http_generate,
    create_existing_native_overflow_delegate,
    default_endpoint_policy,
    disposable_endpoint_url,
    execute_given_input_accuracy_support_http_run,
    locked_stage1_accuracy_support_sampling,
    validate_disposable_completions_url,
)
from runtime.mimo_stage1_given_input_accuracy_support_runner import (
    lead_accuracy_support_run_authorized,
    unauthorized_run_refusal_receipt,
)
from runtime.mimo_stage1_gold_lock_given_input import (
    DEFAULT_GOLD_LOCK_PATH,
    DEFAULT_S12_RESULTS_DIR,
)


class AccuracySupportHttpAdapterTests(unittest.TestCase):
    def test_existing_native_overflow_delegate_reuses_pinned_compactor(self):
        messages = [
            {"role": "assistant", "content": "x" * 8000},
            {"role": "user", "content": "active question"},
        ]
        compacted = [{"role": "assistant", "content": "restored"}]
        with patch(
            "runtime.mimo_stage1_given_input_accuracy_support_http.run_native_do_compact_on_messages",
            return_value=(compacted, {"native_compact_applied": True}),
        ) as compact:
            delegate = create_existing_native_overflow_delegate(
                "http://127.0.0.1:18420/v1/chat/completions"
            )
            result = delegate(messages, 17000, 16384)
        self.assertEqual(result[-1], messages[-1])
        self.assertEqual(result[0], compacted[0])
        compact.assert_called_once()
        self.assertEqual(delegate.last_receipt["input_tokens_before"], 17000)
        self.assertTrue(delegate.last_receipt["latest_user_turn_reappended"])

    def test_locked_http_body_sample(self):
        messages = build_first_pass_messages("What is 2+2? Plain text only.")
        body = build_accuracy_support_http_request_body(messages)
        self.assertEqual(
            {k: body[k] for k in ("model", "temperature", "seed", "max_tokens")},
            {
                "model": "bench",
                "temperature": 0.4,
                "seed": 1,
                "max_tokens": 1024,
            },
        )
        self.assertTrue(body["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(len(body["messages"]), 2)
        self.assertIn("Answer the following verbatim question", body["messages"][1]["content"])

    def test_isolated_measurement_can_lower_output_budget_without_changing_other_sampling(self):
        messages = build_first_pass_messages("What is 2+2? Plain text only.")
        body = build_accuracy_support_http_request_body(messages, max_tokens=64)
        self.assertEqual(body["max_tokens"], 64)
        self.assertEqual(body["temperature"], 0.4)
        self.assertEqual(body["seed"], 1)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True})

    def test_default_endpoint_policy_uses_18420_not_8080(self):
        policy = default_endpoint_policy()
        self.assertEqual(_HTTP_TIMEOUT_SECONDS, 7200)
        self.assertIn(8080, policy["forbidden_host_ports"])
        self.assertNotIn("8080", policy["fallback_when_env_unset"])
        self.assertIn("18420", policy["fallback_when_env_unset"])
        self.assertEqual(
            disposable_endpoint_url(env={}),
            "http://127.0.0.1:18420/v1/chat/completions",
        )

    def test_forbidden_endpoint_urls_refused(self):
        for bad in (
            "http://127.0.0.1:8080/v1/chat/completions",
            "http://127.0.0.1:18080/v1/chat/completions",
            "http://ai-mimo9b.local:18420/v1/chat/completions",
        ):
            with self.assertRaises(AccuracySupportRunRefusedError, msg=bad):
                validate_disposable_completions_url(bad)

    def test_create_http_generate_refused_without_auth(self):
        with self.assertRaises(AccuracySupportRunRefusedError):
            create_accuracy_support_http_generate(env={})

    def test_unauthorized_http_execute_refused(self):
        refusal = unauthorized_run_refusal_receipt(env={})
        self.assertEqual(refusal["mode"], "refused")
        self.assertFalse(lead_accuracy_support_run_authorized({}))

        def transport(_url, _body):
            raise AssertionError("transport must not run without authorization")

        with self.assertRaises(AccuracySupportRunRefusedError):
            execute_given_input_accuracy_support_http_run(
                "arxiv2305.04091v3:A1.T17:e1",
                env={},
                transport=transport,
            )

    def test_authorized_8080_url_refused_before_transport(self):
        def transport(_url, _body):
            raise AssertionError("transport must not run for forbidden port 8080")

        with self.assertRaises(AccuracySupportRunRefusedError):
            execute_given_input_accuracy_support_http_run(
                "arxiv2305.04091v3:A1.T17:e1",
                endpoint_url="http://127.0.0.1:8080/v1/chat/completions",
                env={_LEAD_AUTH_ENV: "1"},
                transport=transport,
            )


@unittest.skipUnless(
    DEFAULT_GOLD_LOCK_PATH.is_file() and DEFAULT_S12_RESULTS_DIR.is_dir(),
    "gold lock / S1-2 artifacts missing",
)
class AccuracySupportHttpFakeTransportTests(unittest.TestCase):
    def test_authorized_fake_transport_records_posts_and_wall_time(self):
        posted: list[dict] = []
        scripted = ["Answer (D) $97", _VERDICT_NO]
        idx = [0]

        def fake_transport(_url: str, body: dict) -> dict:
            posted.append(copy.deepcopy(body))
            content = scripted[min(idx[0], len(scripted) - 1)]
            idx[0] += 1
            return {"choices": [{"message": {"content": content}}]}

        receipt = execute_given_input_accuracy_support_http_run(
            "arxiv2305.04091v3:A1.T17:e1",
            endpoint_url="http://127.0.0.1:18420/v1/chat/completions",
            env={_LEAD_AUTH_ENV: "1"},
            transport=fake_transport,
        )
        self.assertTrue(receipt["http_generate_used"])
        self.assertFalse(receipt["live_llama_started"])
        self.assertEqual(len(posted), 2)
        self.assertFalse(receipt["accuracy_support"]["self_check_skipped"])
        self.assertGreater(receipt["wall_time_seconds"], 0.0)
        self.assertFalse(receipt["prompt_shape_note"]["same_prompt_as_s12_remeasure"])
        self.assertEqual(
            posted[0]["model"],
            locked_stage1_accuracy_support_sampling()["model"],
        )
        self.assertIn("answers", receipt)
        self.assertIn("grading_after_generation", receipt)

    def test_revision_pass_can_receive_reserved_answer_budget(self):
        posted: list[dict] = []
        scripted = [
            "The total is 1350 and the answer is incomplete.",
            "The checklist is incomplete.",
            "The wage is $97, so the correct answer is (D).",
        ]
        index = [0]

        def fake_transport(_url: str, body: dict) -> dict:
            posted.append(copy.deepcopy(body))
            content = scripted[min(index[0], len(scripted) - 1)]
            index[0] += 1
            return {"choices": [{"message": {"content": content}}]}

        receipt = execute_given_input_accuracy_support_http_run(
            "arxiv2305.04091v3:A1.T17:e1",
            endpoint_url="http://127.0.0.1:18420/v1/chat/completions",
            env={_LEAD_AUTH_ENV: "1"},
            transport=fake_transport,
            max_tokens=64,
            revision_max_tokens=128,
        )
        self.assertEqual([body["max_tokens"] for body in posted], [64, 64, 128])
        self.assertTrue(receipt["accuracy_support"]["revised"])
        self.assertTrue(receipt["grading_after_generation"]["final"]["pass"])
        self.assertEqual(receipt["revision_max_tokens"], 128)

    def test_self_check_and_revision_can_share_reserved_recovery_budget(self):
        posted: list[dict] = []
        scripted = [
            "The total is 1350 and the answer is incomplete.",
            "The answer lacks the required choice.\nVERDICT: CONTRADICTION_FOUND\n- multiple-choice letter missing",
            "The wage is $97, so the correct answer is (D).",
        ]
        index = [0]

        def fake_transport(_url: str, body: dict) -> dict:
            posted.append(copy.deepcopy(body))
            content = scripted[min(index[0], len(scripted) - 1)]
            index[0] += 1
            return {"choices": [{"message": {"content": content}}]}

        receipt = execute_given_input_accuracy_support_http_run(
            "arxiv2305.04091v3:A1.T17:e1",
            endpoint_url="http://127.0.0.1:18420/v1/chat/completions",
            env={_LEAD_AUTH_ENV: "1"},
            transport=fake_transport,
            max_tokens=64,
            self_check_max_tokens=128,
            revision_max_tokens=128,
        )
        self.assertEqual([body["max_tokens"] for body in posted], [64, 128, 128])
        self.assertEqual(receipt["accuracy_support"]["self_check_issue_count"], 1)
        self.assertTrue(receipt["grading_after_generation"]["final"]["pass"])
        self.assertEqual(receipt["self_check_max_tokens"], 128)

    def test_native_input_preflight_drives_capacity_and_budget_wire(self):
        posted: list[tuple[str, dict]] = []
        scripted = ["Answer (D) $97", _VERDICT_NO]
        index = [0]

        def fake_transport(url: str, body: dict) -> dict:
            posted.append((url, copy.deepcopy(body)))
            if url.endswith("/v1/chat/completions/input_tokens"):
                return {"input_tokens": 120}
            content = scripted[min(index[0], len(scripted) - 1)]
            index[0] += 1
            return {"choices": [{"message": {"content": content}}]}

        receipt = execute_given_input_accuracy_support_http_run(
            "arxiv2305.04091v3:A1.T17:e1",
            endpoint_url="http://127.0.0.1:18420/v1/chat/completions",
            env={_LEAD_AUTH_ENV: "1", "MIMO_CONTEXT_WINDOW": "16384"},
            transport=fake_transport,
            measure_input_tokens=True,
            wire_planned_budget=True,
        )
        # One tokenizer preflight is performed before the run and once per
        # actual generation turn so capacity/KV decisions follow the growing
        # self-check context.
        self.assertEqual(len(posted), 5)
        self.assertTrue(posted[0][0].endswith("/v1/chat/completions/input_tokens"))
        self.assertEqual(receipt["context_tokens"], 120)
        self.assertEqual(receipt["context_measurement_source"], "llama_cpp_input_tokens_preflight")
        self.assertTrue(receipt["context_measurement"]["capacity_judgement"]["answer_reserve_satisfied"])
        self.assertTrue(receipt["dynamic_budget_wire"]["enabled"])
        self.assertIsNotNone(receipt["dynamic_budget_wire"]["requested_tokens"])
        generation_bodies = [body for url, body in posted if url.endswith("/v1/chat/completions")]
        self.assertEqual(len(generation_bodies), 2)
        self.assertTrue(all(body.get("cache_prompt") is True for body in generation_bodies))
        self.assertTrue(all("reasoning_budget_tokens" in body for body in generation_bodies))

    def test_per_turn_overflow_disables_kv_and_bounds_answer_headroom(self):
        posted: list[tuple[str, dict]] = []
        scripted = ["Answer (D) $97", _VERDICT_NO]

        def fake_transport(url: str, body: dict) -> dict:
            posted.append((url, copy.deepcopy(body)))
            if url.endswith("/v1/chat/completions/input_tokens"):
                return {"input_tokens": 16000}
            return {"choices": [{"message": {"content": scripted.pop(0)}}]}

        receipt = execute_given_input_accuracy_support_http_run(
            "arxiv2305.04091v3:A1.T17:e1",
            endpoint_url="http://127.0.0.1:18420/v1/chat/completions",
            env={_LEAD_AUTH_ENV: "1", "MIMO_CONTEXT_WINDOW": "16384"},
            transport=fake_transport,
            max_tokens=1024,
            measure_input_tokens=True,
            wire_planned_budget=True,
        )
        generation_bodies = [body for url, body in posted if url.endswith("/v1/chat/completions")]
        self.assertEqual(len(generation_bodies), 2)
        self.assertTrue(all(body["cache_prompt"] is False for body in generation_bodies))
        self.assertTrue(all(body["max_tokens"] == 384 for body in generation_bodies))
        # The planner requested 320 for this medium item; the 383 headroom
        # ceiling does not lower it, so 320 is sent.
        # The visible answer has no positive VERIFIED constraint state, so
        # capacity pressure must not be mistaken for semantic resolution.
        self.assertEqual(
            [body["reasoning_budget_tokens"] for body in generation_bodies],
            [320, 320],
        )
        observations = receipt["per_request_capacity_observations"]
        self.assertEqual(len(observations), 2)
        self.assertTrue(all(item["capacity_decision"] == "overflow_disable_kv_bound_answer" for item in observations))

    def test_input_over_context_delegates_once_then_remeasures_and_resumes(self):
        posted: list[tuple[str, dict]] = []
        measurements = iter([17000, 17000, 120, 120, 120])
        scripted = iter(["The answer is $97.", _VERDICT_NO, "The answer is (D) $97."])
        delegated: list[tuple[int, int]] = []

        def fake_transport(url: str, body: dict) -> dict:
            posted.append((url, copy.deepcopy(body)))
            if url.endswith("/v1/chat/completions/input_tokens"):
                return {"input_tokens": next(measurements)}
            return {"choices": [{"message": {"content": next(scripted)}}]}

        def delegate(messages: list[dict[str, str]], measured: int, limit: int) -> list[dict[str, str]]:
            delegated.append((measured, limit))
            return [*messages, {"role": "user", "content": "checkpoint-restored-context"}]

        with tempfile.TemporaryDirectory() as directory:
            receipt_path = Path(directory) / "overflow-receipt.json"
            receipt = execute_given_input_accuracy_support_http_run(
                "arxiv2305.04091v3:A1.T17:e1",
                endpoint_url="http://127.0.0.1:18420/v1/chat/completions",
                env={_LEAD_AUTH_ENV: "1", "MIMO_CONTEXT_WINDOW": "16384"},
                transport=fake_transport,
                measure_input_tokens=True,
                overflow_delegate=delegate,
                receipt_path=receipt_path,
            )
            persisted = json.loads(receipt_path.read_text(encoding="utf-8"))
        generation_bodies = [body for url, body in posted if url.endswith("/v1/chat/completions")]
        self.assertEqual(len(generation_bodies), 3)
        self.assertEqual(delegated, [(17000, 16384)])
        self.assertTrue(receipt["overflow_delegate_connected"])
        self.assertEqual(
            persisted["durable_request_checkpoints"][0]["message_kind"],
            "overflow_precompaction",
        )
        self.assertFalse(persisted["durable_request_checkpoints"][0]["capacity"]["generation_posted"])
        self.assertTrue(any(
            item["capacity_decision"] == "delegated_checkpoint_compaction_resumed"
            and item["overflow_delegated"]
            for item in receipt["per_request_capacity_observations"]
        ))

    def test_input_over_context_is_refused_before_generation(self):
        posted: list[tuple[str, dict]] = []

        def fake_transport(url: str, body: dict) -> dict:
            posted.append((url, copy.deepcopy(body)))
            if url.endswith("/v1/chat/completions/input_tokens"):
                return {"input_tokens": 17000}
            raise AssertionError("generation must not be posted for over-context input")

        with self.assertRaises(AccuracySupportRunRefusedError):
            execute_given_input_accuracy_support_http_run(
                "arxiv2305.04091v3:A1.T17:e1",
                endpoint_url="http://127.0.0.1:18420/v1/chat/completions",
                env={_LEAD_AUTH_ENV: "1", "MIMO_CONTEXT_WINDOW": "16384"},
                transport=fake_transport,
                measure_input_tokens=True,
            )
        self.assertTrue(posted)
        self.assertTrue(all(url.endswith("/input_tokens") for url, _ in posted))

    def test_overflow_delegate_must_restore_completion_headroom_not_just_context_fit(self):
        posted: list[tuple[str, dict]] = []
        measurements = iter([17000, 17000, 16383])

        def fake_transport(url: str, body: dict) -> dict:
            posted.append((url, copy.deepcopy(body)))
            if url.endswith("/v1/chat/completions/input_tokens"):
                return {"input_tokens": next(measurements)}
            raise AssertionError("generation must not be posted without completion headroom")

        def delegate(messages: list[dict[str, str]], _measured: int, _limit: int) -> list[dict[str, str]]:
            return [*messages, {"role": "user", "content": "still-too-large-for-reserve"}]

        with self.assertRaises(AccuracySupportRunRefusedError):
            execute_given_input_accuracy_support_http_run(
                "arxiv2305.04091v3:A1.T17:e1",
                endpoint_url="http://127.0.0.1:18420/v1/chat/completions",
                env={_LEAD_AUTH_ENV: "1", "MIMO_CONTEXT_WINDOW": "16384"},
                transport=fake_transport,
                measure_input_tokens=True,
                overflow_delegate=delegate,
            )
        self.assertTrue(posted)
        self.assertTrue(all(url.endswith("/input_tokens") for url, _ in posted))

    def test_context_boundary_16383_and_16384_refuses_without_invalid_max_tokens(self):
        for measured in (16383, 16384):
            posted: list[tuple[str, dict]] = []

            def fake_transport(url: str, body: dict, measured=measured) -> dict:
                posted.append((url, copy.deepcopy(body)))
                if url.endswith("/v1/chat/completions/input_tokens"):
                    return {"input_tokens": measured}
                raise AssertionError("generation must not be posted at context boundary")

            with self.assertRaises(AccuracySupportRunRefusedError):
                execute_given_input_accuracy_support_http_run(
                    "arxiv2305.04091v3:A1.T17:e1",
                    endpoint_url="http://127.0.0.1:18420/v1/chat/completions",
                    env={_LEAD_AUTH_ENV: "1", "MIMO_CONTEXT_WINDOW": "16384"},
                    transport=fake_transport,
                    measure_input_tokens=True,
                )
            self.assertTrue(posted)
            self.assertTrue(all(url.endswith("/input_tokens") for url, _ in posted))

    def test_budget_reallocation_is_recorded_and_sent_after_first_turn(self):
        posted: list[dict] = []
        scripted = ["Answer (D) $97", _VERDICT_NO]

        def fake_transport(_url: str, body: dict) -> dict:
            posted.append(copy.deepcopy(body))
            return {"choices": [{"message": {"content": scripted.pop(0)}}]}

        receipt = execute_given_input_accuracy_support_http_run(
            "arxiv2305.04091v3:A1.T17:e1",
            endpoint_url="http://127.0.0.1:18420/v1/chat/completions",
            env={_LEAD_AUTH_ENV: "1"},
            transport=fake_transport,
            wire_planned_budget=True,
        )
        observations = receipt["budget_reallocation_observations"]
        self.assertTrue(observations)
        self.assertTrue(all(item["source"] == "bounded_reallocation" for item in observations))
        self.assertTrue(all("reasoning_budget_tokens" in body for body in posted))

    def test_independent_cove_keeps_initial_budget_before_reallocation(self):
        posted: list[dict] = []
        scripted = iter(["The wage is $97, option (D).", "The wage is $97, option (D).", _VERDICT_NO])

        def fake_transport(_url: str, body: dict) -> dict:
            posted.append(copy.deepcopy(body))
            return {"choices": [{"message": {"content": next(scripted)}}]}

        execute_accuracy_support_http_run = execute_given_input_accuracy_support_http_run
        execute_accuracy_support_http_run(
            "arxiv2305.04091v3:A1.T17:e1",
            endpoint_url="http://127.0.0.1:18420/v1/chat/completions",
            env={_LEAD_AUTH_ENV: "1"},
            transport=fake_transport,
            wire_planned_budget=True,
            independent_cove=True,
        )
        self.assertEqual(
            [body["reasoning_budget_tokens"] for body in posted],
            [320, 320, 320],
        )

    def test_independent_cove_disagreement_protects_self_check_budget(self):
        posted: list[dict] = []
        scripted = iter([
            "The answer is yes.",
            "The answer is no.",
            "VERDICT: NO_CONTRADICTION\nCRITIQUE: none",
        ])

        def fake_transport(_url: str, body: dict) -> dict:
            posted.append(copy.deepcopy(body))
            return {"choices": [{"message": {"content": next(scripted)}}]}

        execute_given_input_accuracy_support_http_run(
            "arxiv2305.04091v3:A1.T26:e1",
            endpoint_url="http://127.0.0.1:18420/v1/chat/completions",
            env={_LEAD_AUTH_ENV: "1"},
            transport=fake_transport,
            wire_planned_budget=True,
            independent_cove=True,
        )
        self.assertGreaterEqual(len(posted), 3)
        self.assertEqual(posted[0]["reasoning_budget_tokens"], 512)
        self.assertEqual(posted[1]["reasoning_budget_tokens"], 512)

    def test_receipt_path_durably_checkpoints_each_completed_public_turn(self):
        scripted = iter(["The wage is $97, option (D).", _VERDICT_NO])

        def fake_transport(_url: str, _body: dict) -> dict:
            return {"choices": [{"message": {"content": next(scripted)}}]}

        with tempfile.TemporaryDirectory() as directory:
            receipt_path = Path(directory) / "receipt.json"
            receipt = execute_given_input_accuracy_support_http_run(
                "arxiv2305.04091v3:A1.T17:e1",
                endpoint_url="http://127.0.0.1:18420/v1/chat/completions",
                env={_LEAD_AUTH_ENV: "1"},
                transport=fake_transport,
                receipt_path=receipt_path,
            )
            persisted = json.loads(receipt_path.read_text(encoding="utf-8"))

        self.assertEqual(persisted["schema"], receipt["schema"])
        self.assertEqual(persisted["item_id"], "arxiv2305.04091v3:A1.T17:e1")
        checkpoints = persisted["durable_request_checkpoints"]
        self.assertEqual(len(checkpoints), 2)
        self.assertEqual(checkpoints[0]["message_kind"], "first_pass")
        self.assertEqual(checkpoints[0]["public_answer"], "The wage is $97, option (D).")
        self.assertIsNone(checkpoints[1]["public_answer"])
        self.assertEqual(checkpoints[1]["message_kind"], "self_check")
        self.assertEqual(len(checkpoints[0]["response_sha256"]), 64)

    def test_receipt_path_persists_failed_timeout_before_reraising(self):
        def timeout_transport(_url: str, _body: dict) -> dict:
            raise TimeoutError("mock completion timeout")

        with tempfile.TemporaryDirectory() as directory:
            receipt_path = Path(directory) / "timeout-receipt.json"
            with self.assertRaises(TimeoutError):
                execute_given_input_accuracy_support_http_run(
                    "arxiv2305.04091v3:A1.T17:e1",
                    endpoint_url="http://127.0.0.1:18420/v1/chat/completions",
                    env={_LEAD_AUTH_ENV: "1"},
                    transport=timeout_transport,
                    wire_planned_budget=True,
                    receipt_path=receipt_path,
                )
            persisted = json.loads(receipt_path.read_text(encoding="utf-8"))

        self.assertEqual(persisted["status"], "FAILED")
        self.assertEqual(persisted["request_count"], 0)
        self.assertEqual(persisted["failure"]["type"], "TimeoutError")
        self.assertEqual(persisted["item_id"], "arxiv2305.04091v3:A1.T17:e1")
        self.assertTrue(persisted["budget"]["planned"])
        self.assertEqual(persisted["budget"]["requested_reasoning_budget_tokens"], 320)

    def test_receipt_path_persists_forced_interrupt_before_reraising(self):
        def interrupt_transport(_url: str, _body: dict) -> dict:
            raise KeyboardInterrupt()

        with tempfile.TemporaryDirectory() as directory:
            receipt_path = Path(directory) / "interrupt-receipt.json"
            with self.assertRaises(KeyboardInterrupt):
                execute_given_input_accuracy_support_http_run(
                    "arxiv2305.04091v3:A1.T17:e1",
                    endpoint_url="http://127.0.0.1:18420/v1/chat/completions",
                    env={_LEAD_AUTH_ENV: "1"},
                    transport=interrupt_transport,
                    receipt_path=receipt_path,
                )
            persisted = json.loads(receipt_path.read_text(encoding="utf-8"))

        self.assertEqual(persisted["status"], "FAILED")
        self.assertEqual(persisted["failure"]["type"], "KeyboardInterrupt")

    def test_receipt_path_unspecified_does_not_claim_persistence(self):
        scripted = iter(["The wage is $97, option (D).", _VERDICT_NO])

        def fake_transport(_url: str, _body: dict) -> dict:
            return {"choices": [{"message": {"content": next(scripted)}}]}

        receipt = execute_given_input_accuracy_support_http_run(
            "arxiv2305.04091v3:A1.T17:e1",
            endpoint_url="http://127.0.0.1:18420/v1/chat/completions",
            env={_LEAD_AUTH_ENV: "1"},
            transport=fake_transport,
        )
        self.assertIsNone(receipt["durable_checkpoint_path"])
        self.assertEqual(receipt["durable_request_checkpoints"], [])


class AccuracySupportHttpReasoningProbeTests(unittest.TestCase):
    """Actual loopback provider fixture; reasoning presence is not internal tokens."""
    def setUp(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading
        self.responses=[]
        self.posts=[]
        outer=self
        class Backend(BaseHTTPRequestHandler):
            def log_message(self,*_):pass
            def do_POST(self):
                outer.posts.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                body=outer.responses.pop(0)
                raw=json.dumps(body).encode()
                self.send_response(200);self.send_header("Content-Type","application/json")
                self.send_header("Content-Length",str(len(raw)));self.end_headers();self.wfile.write(raw)
        server=ThreadingHTTPServer(("127.0.0.1",0),Backend)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        self.addCleanup(thread.join,2);self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        self.endpoint=f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
        self.generate=create_accuracy_support_http_generate(self.endpoint,env={_LEAD_AUTH_ENV:"1"})

    def response(self, text, *, reasoning="PRIVATE_REASONING_MARKER", finish="stop", extra=None):
        msg={"content":text,**(extra or {})}
        if reasoning is not None:msg["reasoning_content"]=reasoning
        return {"choices":[{"message":msg,"finish_reason":finish}]}

    def run_turn(self, question, first, *, independent=False):
        from runtime.mimo_stage1_given_input_accuracy_support import run_bounded_two_pass
        start=len(self.posts)
        self.responses=[first,self.response("INDEPENDENT_ANSWER: 4\nINDEPENDENT_STATUS: PASS",reasoning=None),self.response(_VERDICT_NO,reasoning=None),self.response("4",reasoning=None)] if independent else [first,self.response(_VERDICT_NO,reasoning=None),self.response("4",reasoning=None)]
        result=run_bounded_two_pass(question,generate=self.generate,independent_cove=independent)
        return result.to_receipt(),self.posts[start:]

    def test_valid_completed_easy_first_pass_reuses_existing_fast_path(self):
        receipt,posts=self.run_turn("What is 2+2? Answer briefly.",self.response("4"))
        self.assertEqual(len(posts),1)
        self.assertTrue(receipt["self_check_skipped"])
        self.assertTrue(receipt["first_pass_thinking_happened"])
        self.assertEqual(receipt["reasoning_content_chars"],len("PRIVATE_REASONING_MARKER"))
        self.assertNotIn("PRIVATE_REASONING_MARKER",json.dumps(receipt))

    def test_incomplete_invalid_or_absent_reasoning_never_skips_or_reuses_stale(self):
        q="What is 2+2? Answer briefly."
        # Same callback across runs: only a current completed first response qualifies.
        _,posts=self.run_turn(q,self.response("4"));self.assertEqual(len(posts),1)
        for first in (self.response("4",reasoning=None),self.response("4",reasoning="  "),
                      self.response("4",reasoning={"unexpected":"object"}),self.response("4",finish="length"),
                      self.response("4",finish=None),self.response("4",extra={"tool_calls":[{}]}),
                      self.response("4",extra={"function_call":{}}),self.response(" "),
                      {**self.response("4"),"error":{"code":"FIXTURE"}},
                      {"choices":[self.response("4")["choices"][0],self.response("5")["choices"][0]]}):
            with self.subTest(first=first):
                receipt,posts=self.run_turn(q,first)
                self.assertGreaterEqual(len(posts),2)
                self.assertFalse(receipt["self_check_skipped"])
                self.assertFalse(receipt["first_pass_thinking_happened"])

    def test_overflow_adjustment_never_enables_fast_path(self):
        counts=iter([16000,120])
        self.generate=create_accuracy_support_http_generate(
            self.endpoint,env={_LEAD_AUTH_ENV:"1"},context_limit=16384,
            input_token_measurement=lambda _messages:next(counts))
        receipt,posts=self.run_turn("What is 2+2? Answer briefly.",self.response("4"))
        self.assertEqual(len(posts),2)
        self.assertLess(posts[0]["max_tokens"],posts[1]["max_tokens"])
        self.assertFalse(receipt["self_check_skipped"])

    def test_observation_is_consumed_once_and_reset_on_every_new_turn(self):
        self.responses=[self.response("4"),self.response(_VERDICT_NO,reasoning="second pass")]
        self.generate(build_first_pass_messages("What is 2+2? Answer briefly."))
        probe=self.generate.probe_last_first_pass_thinking
        self.assertEqual(probe(),(True,len("PRIVATE_REASONING_MARKER")))
        self.assertIsNone(probe())
        self.generate([{"role":"system","content":"sys"},{"role":"user","content":"Self-check pass only."}])
        self.assertIsNone(probe())

    def test_complex_question_detected_issue_and_explicit_cove_keep_verification(self):
        for q,answer,independent in (("What was his wage on the 8th day? Answer Choices: (A) $83 (B) $92 (C) $90 (D) $97 (E) $104","(D) $97",False),
                ("How many legs on one dog? Plain text only.","unknown",False),
                ("What is 2+2? Answer briefly.","4",True)):
            with self.subTest(question=q,independent=independent):
                receipt,posts=self.run_turn(q,self.response(answer),independent=independent)
                self.assertFalse(receipt["self_check_skipped"])
                self.assertGreaterEqual(len(posts),3 if independent else 2)
                self.assertTrue(receipt["first_pass_thinking_happened"])
                if independent:
                    self.assertTrue(receipt["cove_independence"]["used"])
                    self.assertEqual(receipt["self_check_policy"]["reason"],"independent_cove_requested")
                    self.assertTrue(posts[1]["messages"][-1]["content"].startswith("Independent verification pass."))


if __name__ == "__main__":
    unittest.main()
