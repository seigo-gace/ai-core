import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.mimo_gate_credential import (  # noqa: E402
    ModelGateCredentialError,
    resolve_model_gate_key,
)

FIXTURE_SECRET = "fixture-gate-key-abcdef0123456789"


class ResolveModelGateKeyTests(unittest.TestCase):
    def test_environ_wins_over_file(self) -> None:
        env_key = "environment-key-wins-16"
        with tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8") as handle:
            handle.write(f"AI_CORE_API_KEY={FIXTURE_SECRET}\n")
            path = handle.name
        try:
            resolved = resolve_model_gate_key(
                {"AI_CORE_API_KEY": env_key},
                env_file=path,
                default_env_file=path,
            )
        finally:
            os.unlink(path)
        self.assertEqual(resolved, env_key)

    def test_default_file_used_when_env_empty(self) -> None:
        with tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8") as handle:
            handle.write(f'AI_CORE_API_KEY="{FIXTURE_SECRET}"\n')
            path = handle.name
        try:
            resolved = resolve_model_gate_key(
                {},
                env_file=None,
                default_env_file=path,
            )
        finally:
            os.unlink(path)
        self.assertEqual(resolved, FIXTURE_SECRET)

    def test_short_key_rejected(self) -> None:
        with self.assertRaises(ModelGateCredentialError) as ctx:
            resolve_model_gate_key({"AI_CORE_API_KEY": "short"})
        self.assertEqual(ctx.exception.code, "MODEL_GATE_CREDENTIAL_REQUIRED")
        self.assertEqual(str(ctx.exception), "MODEL_GATE_CREDENTIAL_REQUIRED")
        self.assertNotIn("short", str(ctx.exception))

    def test_webhook_only_file_raises_rejected(self) -> None:
        with tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8") as handle:
            handle.write("INTERNAL_EVENT_API_TOKEN=not-the-gate-key-value\n")
            handle.write("ADMIN_TOKEN=also-not-gate-key-ok\n")
            path = handle.name
        try:
            with self.assertRaises(ModelGateCredentialError) as ctx:
                resolve_model_gate_key({}, env_file=path, default_env_file=path)
        finally:
            os.unlink(path)
        self.assertEqual(ctx.exception.code, "WEBHOOK_GATEWAY_KEY_REJECTED")
        self.assertNotIn(FIXTURE_SECRET, str(ctx.exception))

    def test_missing_file_raises_required(self) -> None:
        missing = Path(tempfile.gettempdir()) / "mimo-gate-missing-env-file"
        with self.assertRaises(ModelGateCredentialError) as ctx:
            resolve_model_gate_key(
                {},
                env_file=str(missing),
                default_env_file=missing,
            )
        self.assertEqual(ctx.exception.code, "MODEL_GATE_CREDENTIAL_REQUIRED")

    def test_missing_key_in_file_raises_required(self) -> None:
        with tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8") as handle:
            handle.write("OTHER=value\n")
            path = handle.name
        try:
            with self.assertRaises(ModelGateCredentialError) as ctx:
                resolve_model_gate_key({}, env_file=path, default_env_file=path)
        finally:
            os.unlink(path)
        self.assertEqual(ctx.exception.code, "MODEL_GATE_CREDENTIAL_REQUIRED")
        self.assertNotIn(FIXTURE_SECRET, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()