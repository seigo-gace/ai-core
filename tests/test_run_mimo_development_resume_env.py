import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run-mimo-development.sh"
FAKE_API_KEY = "fixture-gate-key-abcdef0123456789"


class RunMimoDevelopmentResumeEnvTests(unittest.TestCase):
    def _run_script(self, env: dict[str, str], docker_capture: Path) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory() as workspace:
            workspace_path = Path(workspace)
            repo = workspace_path / "repo"
            repo.mkdir()
            candidate = workspace_path / "candidate"
            candidate.mkdir()
            stub_bin = workspace_path / "bin"
            stub_bin.mkdir()
            docker_stub = stub_bin / "docker"
            docker_stub.write_text(
                "#!/usr/bin/env bash\n"
                'if [[ "${1:-}" != compose ]]; then exit 97; fi\n'
                f'printf "%s\\n" "$*" >>"{docker_capture}"\n'
                "exit 0\n",
                encoding="utf-8",
            )
            docker_stub.chmod(0o755)
            run_env = os.environ.copy()
            run_env.update(env)
            run_env["PATH"] = f"{stub_bin}{os.pathsep}{run_env.get('PATH', '')}"
            run_env["AI_CORE_API_KEY"] = FAKE_API_KEY
            run_env["MIMO_CANDIDATE_HOST"] = str(candidate)
            return subprocess.run(
                ["bash", str(SCRIPT), str(repo), "fixture task"],
                env=run_env,
                capture_output=True,
                text=True,
                check=False,
            )

    def test_partial_resume_binding_fails_before_docker(self) -> None:
        result = self._run_script(
            {
                "MIMO_RESUME_MANIFEST": "/fixture/resume-manifest.json",
            },
            Path(tempfile.mktemp()),
        )
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stderr.strip(), "MIMO_RESUME_BINDING_REQUIRED")
        self.assertNotIn("/fixture/resume-manifest.json", result.stderr)

    def test_both_resume_variables_forwarded_to_compose(self) -> None:
        with tempfile.NamedTemporaryFile(delete=False) as capture_handle:
            capture_path = Path(capture_handle.name)
        try:
            manifest = "/fixture/resume-manifest.json"
            digest = "deadbeef" * 8
            result = self._run_script(
                {
                    "MIMO_RESUME_MANIFEST": manifest,
                    "MIMO_RESUME_MANIFEST_SHA256": digest,
                },
                capture_path,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            forwarded = capture_path.read_text(encoding="utf-8")
            self.assertIn("-e", forwarded)
            self.assertIn(f"MIMO_RESUME_MANIFEST={manifest}", forwarded)
            self.assertIn(f"MIMO_RESUME_MANIFEST_SHA256={digest}", forwarded)
        finally:
            capture_path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()