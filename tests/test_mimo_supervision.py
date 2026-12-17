import json
import os
import signal
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
import unittest
from pathlib import Path

from runtime.mimo_supervision import (
    atomic_write_bytes,
    classify_exit,
    classify_harness_status,
    install_sigterm_receipt,
    publish_checkpoint,
    read_cgroup_memory,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run-mimo-development.sh"


class SupervisionTests(unittest.TestCase):
    def test_length_exhausted_receipt_is_model_query_error(self) -> None:
        self.assertEqual(
            classify_harness_status(status="ModelQueryError", error_code="MIMO_STREAM_LENGTH_EXHAUSTED"),
            "model_query_error",
        )
        self.assertNotEqual(
            classify_exit(returncode=137, elapsed_seconds=464.022, term_observed=False),
            "model_query_error",
        )

    def test_observed_137_is_external_sigkill_not_a_configured_timeout(self) -> None:
        reason = classify_exit(
            returncode=137,
            elapsed_seconds=464.022,
            configured_timeout_seconds=None,
            term_observed=False,
            memory_events={"oom": 0, "oom_kill": 0, "oom_group_kill": 0},
        )
        self.assertEqual(reason, "sigkill")

    def test_oom_event_classifies_137_as_oom_suspected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cgroup = Path(tmp)
            (cgroup / "memory.events").write_text("oom 1\noom_kill 1\noom_group_kill 0\n", encoding="utf-8")
            (cgroup / "memory.current").write_text("10\n", encoding="utf-8")
            (cgroup / "memory.peak").write_text("20\n", encoding="utf-8")
            observed = read_cgroup_memory(cgroup)
        self.assertTrue(observed["available"])
        self.assertEqual(observed["peak"], 20)
        reason = classify_exit(returncode=137, elapsed_seconds=464.022, memory_events=observed["events"])
        self.assertEqual(reason, "oom_suspected")

    def test_gnu_timeout_exit_is_timeout(self) -> None:
        completed = subprocess.run(["timeout", "--signal=TERM", "1", "sleep", "5"], timeout=10, check=False)
        self.assertEqual(completed.returncode, 124)
        self.assertEqual(
            classify_exit(returncode=completed.returncode, elapsed_seconds=1, configured_timeout_seconds=1),
            "timeout",
        )

    def test_checkpoint_publication_is_atomic_and_advances_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            first = publish_checkpoint(directory, step=1, patch=b"same\n", status="same\n")
            second = publish_checkpoint(directory, step=2, patch=b"same\n", status="same\n")
            third = publish_checkpoint(directory, step=3, patch=b"changed\n", status="changed\n")
            self.assertEqual(first["generation"], 1)
            self.assertEqual(second["generation"], 2)
            self.assertEqual(first["patch_sha256"], second["patch_sha256"])
            self.assertEqual(third["generation"], 3)
            self.assertNotEqual(third["patch_sha256"], second["patch_sha256"])
            self.assertNotEqual(third["manifest_sha256"], second["manifest_sha256"])
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["generation"], 3)
            self.assertEqual(manifest["patch_sha256"], third["patch_sha256"])
            self.assertEqual((directory / "step-0003.patch").read_bytes(), b"changed\n")
            leftovers = [path.name for path in directory.iterdir() if path.name.startswith(".")]
            self.assertEqual(leftovers, [".checkpoint.lock"])
            atomic_write_bytes(directory / "receipt.json", b'{"ok":true}\n')
            self.assertEqual((directory / "receipt.json").read_bytes(), b'{"ok":true}\n')

    def test_identical_patch_republish_advances_manifest_without_rewriting_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            first = publish_checkpoint(directory, step=1, patch=b"same\n", status="same\n")
            patch_path = directory / "step-0001.patch"
            before = patch_path.read_bytes()
            time.sleep(0.02)
            second = publish_checkpoint(
                directory,
                step=1,
                patch=b"same\n",
                status="same\n",
                verification_status="verified",
            )
            self.assertEqual(first["generation"], 1)
            self.assertEqual(second["generation"], 2)
            self.assertEqual(patch_path.read_bytes(), before)
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["step_index"], 1)
            self.assertEqual(manifest["verification_status"], "verified")
            self.assertIsNone(manifest["receipt_digest"])

    def test_concurrent_publication_keeps_every_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            errors: list[BaseException] = []

            def publish(step: int) -> None:
                try:
                    publish_checkpoint(directory, step=step, patch=f"body-{step}\n".encode(), status="ok\n")
                except BaseException as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=publish, args=(step,)) for step in (1, 2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(errors, [])
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["generation"], 2)

    def test_sigterm_writes_receipt_and_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipt = root / "receipt.json"
            checkpoints = root / "checkpoints"
            ready = root / "ready"
            script = (
                "import sys, time\n"
                "from pathlib import Path\n"
                "sys.path.insert(0, sys.argv[1])\n"
                "from runtime.mimo_supervision import install_sigterm_receipt\n"
                "install_sigterm_receipt(Path(sys.argv[2]), Path(sys.argv[3]), b'forced-checkpoint\\n')\n"
                "Path(sys.argv[4]).write_text('ready')\n"
                "time.sleep(30)\n"
            )
            process = subprocess.Popen(
                ["python3", "-c", script, str(ROOT), str(receipt), str(checkpoints), str(ready)],
                cwd=ROOT,
            )
            deadline = time.monotonic() + 5
            while not ready.exists():
                if time.monotonic() > deadline:
                    process.kill()
                    self.fail("supervision process did not become ready")
                if process.poll() is not None:
                    self.fail(f"supervision process exited early: {process.returncode}")
                time.sleep(0.02)
            process.send_signal(signal.SIGTERM)
            self.assertEqual(process.wait(timeout=5), 143)
            saved = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(saved["supervision"]["exit_reason"], "sigterm")
            self.assertEqual(saved["supervision"]["exit_code"], 143)
            self.assertEqual(saved["supervision"]["signal"], signal.SIGTERM)
            self.assertTrue(saved["supervision"]["signal_received_at"])
            self.assertTrue(saved["supervision"]["receipt_write_started_at"])
            self.assertEqual(saved["supervision"]["checkpoint_generation"], 1)
            self.assertTrue(saved["supervision"]["checkpoint_patch_sha256"])
            self.assertTrue(saved["supervision"]["peak_rss_kb"] > 0)
            self.assertEqual((checkpoints / "step-0001.patch").read_bytes(), b"forced-checkpoint\n")

    def test_sigterm_during_short_timeout_http_mock_publishes_within_grace(self):
        class SlowHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                time.sleep(2)
                self.send_response(200)
                self.end_headers()
                try:
                    self.wfile.write(b"ok")
                except BrokenPipeError:
                    pass

            def log_message(self, *_args):
                return

        server = HTTPServer(("127.0.0.1", 0), SlowHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                receipt = root / "receipt.json"
                checkpoints = root / "checkpoints"
                ready = root / "ready"
                script = (
                    "import sys, time, urllib.request\n"
                    "from pathlib import Path\n"
                    "sys.path.insert(0, sys.argv[1])\n"
                    "from runtime.mimo_supervision import install_sigterm_receipt\n"
                    "install_sigterm_receipt(Path(sys.argv[2]), Path(sys.argv[3]), b'http-checkpoint\\n')\n"
                    "Path(sys.argv[4]).write_text('ready')\n"
                    "urllib.request.urlopen(sys.argv[5], timeout=0.25).read()\n"
                )
                process = subprocess.Popen(
                    ["python3", "-c", script, str(ROOT), str(receipt), str(checkpoints),
                     str(ready), f"http://127.0.0.1:{server.server_port}/slow"],
                    cwd=ROOT,
                )
                deadline = time.monotonic() + 5
                while not ready.exists():
                    if time.monotonic() > deadline:
                        process.kill()
                        self.fail("HTTP mock process did not become ready")
                    time.sleep(0.02)
                started = time.monotonic()
                process.send_signal(signal.SIGTERM)
                self.assertEqual(process.wait(timeout=20), 143)
                self.assertLess(time.monotonic() - started, 20)
                saved = json.loads(receipt.read_text(encoding="utf-8"))
                self.assertEqual(saved["status"], "Interrupted")
                self.assertEqual(saved["supervision"]["exit_reason"], "sigterm")
                self.assertTrue(saved["supervision"]["signal_received_at"])
                self.assertTrue(saved["supervision"]["receipt_write_started_at"])
                self.assertEqual((checkpoints / "step-0001.patch").read_bytes(), b"http-checkpoint\n")
        finally:
            server.shutdown()
            server.server_close()

    def test_timeout_wrapper_is_opt_in(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            repo = workspace / "repo"
            repo.mkdir()
            candidate = workspace / "candidate"
            candidate.mkdir()
            stub_bin = workspace / "bin"
            stub_bin.mkdir()
            capture = workspace / "commands"
            (stub_bin / "docker").write_text(
                "#!/usr/bin/env bash\n"
                f'printf "docker %s\\n" "$*" >>"{capture}"\n'
                'if [[ "$1" == "compose" && "$*" == *" -d"* ]]; then printf "container-fixture\\n"; fi\n'
                'if [[ "$1" == "wait" ]]; then printf "0\\n"; fi\n'
                "exit 0\n",
                encoding="utf-8",
            )
            (stub_bin / "docker").chmod(0o755)
            env = os.environ.copy()
            env.pop("MIMO_RUN_TIMEOUT_SECONDS", None)
            env["PATH"] = f"{stub_bin}{os.pathsep}{env.get('PATH', '')}"
            env["AI_CORE_API_KEY"] = "fixture-gate-key-abcdef0123456789"
            env["MIMO_CANDIDATE_HOST"] = str(candidate)
            plain = subprocess.run(
                ["bash", str(SCRIPT), str(repo), "fixture task"],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(plain.returncode, 0, msg=plain.stderr)
            plain_text = capture.read_text(encoding="utf-8")
            self.assertIn("docker compose ", plain_text)
            capture.write_text("", encoding="utf-8")
            env["MIMO_RUN_TIMEOUT_SECONDS"] = "30"
            env["MIMO_RUN_KILL_AFTER_SECONDS"] = "5"
            wrapped = subprocess.run(
                ["bash", str(SCRIPT), str(repo), "fixture task"],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(wrapped.returncode, 0, msg=wrapped.stderr)
            self.assertIn("harness_wrapper_start", wrapped.stderr)
            supervision_log = (candidate / "supervision.log").read_text(encoding="utf-8")
            self.assertIn("harness_wrapper_start", supervision_log)
            wrapped_text = capture.read_text(encoding="utf-8")
            self.assertIn("docker compose ", wrapped_text)
            self.assertIn("run -d", wrapped_text)
            self.assertIn("wait container-fixture", wrapped_text)
            self.assertIn("-e MIMO_RUN_TIMEOUT_SECONDS=30", wrapped_text)
            self.assertIn("-e MIMO_RUN_KILL_AFTER_SECONDS=5", wrapped_text)

    def test_timeout_wrapper_signals_detached_container_before_kill(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            repo = workspace / "repo"
            repo.mkdir()
            candidate = workspace / "candidate"
            candidate.mkdir()
            stub_bin = workspace / "bin"
            stub_bin.mkdir()
            capture = workspace / "commands"
            state = workspace / "container.state"
            (stub_bin / "docker").write_text(
                "#!/usr/bin/env bash\n"
                f'state="{state}"\n'
                f'printf "docker %s\\n" "$*" >>"{capture}"\n'
                'if [[ "$1" == "compose" && "$*" == *" -d"* ]]; then printf "container-fixture\\n"; printf "running" >"$state"; exit 0; fi\n'
                'if [[ "$1" == "wait" ]]; then while [[ -f "$state" && "$(cat "$state")" == "running" ]]; do sleep 0.01; done; printf "143\\n"; exit 0; fi\n'
                'if [[ "$1" == "inspect" ]]; then [[ -f "$state" && "$(cat "$state")" == "running" ]] && printf "true\\n" || printf "false\\n"; exit 0; fi\n'
                'if [[ "$1" == "kill" ]]; then if [[ "$3" == "TERM" ]]; then printf "stopped" >"$state"; fi; if [[ "$3" == "KILL" ]]; then printf "killed" >"$state"; fi; exit 0; fi\n'
                'if [[ "$1" == "logs" || "$1" == "rm" ]]; then exit 0; fi\n'
                "exit 0\n",
                encoding="utf-8",
            )
            (stub_bin / "docker").chmod(0o755)
            env = os.environ.copy()
            env["PATH"] = f"{stub_bin}{os.pathsep}{env.get('PATH', '')}"
            env["AI_CORE_API_KEY"] = "fixture-gate-key-abcdef0123456789"
            env["MIMO_CANDIDATE_HOST"] = str(candidate)
            env["MIMO_RUN_TIMEOUT_SECONDS"] = "0.2"
            env["MIMO_RUN_KILL_AFTER_SECONDS"] = "0.2"
            completed = subprocess.run(
                ["bash", str(SCRIPT), str(repo), "fixture task"],
                env=env, capture_output=True, text=True, check=False,
                timeout=10,
            )
            self.assertEqual(completed.returncode, 143, msg=completed.stderr)
            commands = capture.read_text(encoding="utf-8")
            self.assertIn("kill --signal TERM container-fixture", commands)
            self.assertNotIn("kill --signal KILL container-fixture", commands)
            supervision_log = (candidate / "supervision.log").read_text(encoding="utf-8")
            self.assertIn("timeout_send_term", supervision_log)


if __name__ == "__main__":
    unittest.main()
