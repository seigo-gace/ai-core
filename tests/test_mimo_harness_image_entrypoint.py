"""Source-exact smoke of the configured image's direct CLI entrypoint."""
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class HarnessImageEntrypointTests(unittest.TestCase):
    def test_direct_cli_bootstraps_from_dockerfile_runtime_copy_set(self):
        # Materialize only the source files actually declared as Docker COPY
        # inputs. No container, network request, model call or hidden local
        # source fallback is needed to check the direct script import closure.
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            target = directory / "app/runtime"
            target.mkdir(parents=True)
            for line in (ROOT / "Dockerfile.mimo-harness").read_text().splitlines():
                if not line.startswith("COPY "):
                    continue
                words = shlex.split(line)
                if len(words) == 3 and words[0] == "COPY" and words[2].startswith("/app/runtime/"):
                    source = ROOT / words[1]
                    if source.suffix == ".py":
                        shutil.copyfile(source, target / Path(words[2]).name)
            env = dict(os.environ)
            # Preserve external dependency roots but never the original repo.
            dependency_roots = [Path(entry).resolve() for entry in env.get("PYTHONPATH", "").split(os.pathsep)
                                if entry]
            env["PYTHONPATH"] = os.pathsep.join(str(path) for path in dependency_roots
                if path != ROOT and ROOT not in path.parents)
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["HOME"] = str(directory / "home")
            env["XDG_CONFIG_HOME"] = str(directory / "config")
            env["XDG_CACHE_HOME"] = str(directory / "cache")
            result = subprocess.run([sys.executable, str(target / "mimo_harness.py"), "--help"],
                                    cwd=directory, env=env, capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("--repo", result.stdout)
            imports = subprocess.run([sys.executable, "-c",
                "import mimo_harness, mimo_supervision, mimo_lsp, mimo_capabilities, mimo_repository, "
                "mimo_public_context, mimo_public_inference, mimo_given_input_difficulty"],
                cwd=target, env=env, capture_output=True, text=True, timeout=20)
            self.assertEqual(imports.returncode, 0, imports.stderr)
