#!/usr/bin/env python3
"""Resolve Model Gate API key for MiMo harness without mixing webhook gateway credentials."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

DEFAULT_ENV_FILE = Path("/home/admin1/projects/ai-core/.env")
MIN_KEY_LENGTH = 16

WEBHOOK_GATEWAY_ENV_NAMES = frozenset(
    {
        "INTERNAL_EVENT_API_TOKEN",
        "ADMIN_TOKEN",
        "INBOUND_GITHUB_SECRET",
        "INBOUND_GENERIC_SECRET",
        "WEBHOOK_GATEWAY_INTERNAL_TOKEN",
        "MANAGED_CONFIG_API_TOKEN",
    }
)


class ModelGateCredentialError(Exception):
    """Credential resolution failed; message contains a stable error code only."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


def _strip_one_layer_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
        return value[1:-1]
    return value


def _parse_dotenv(text: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, _, rest = line.partition("=")
        key = key.strip()
        if not key:
            continue
        value = _strip_one_layer_quotes(rest.strip())
        parsed[key] = value
    return parsed


def _read_dotenv_file(path: Path) -> dict[str, str]:
    return _parse_dotenv(path.read_text(encoding="utf-8"))


def _validate_key_length(key: str) -> None:
    if len(key) < MIN_KEY_LENGTH:
        raise ModelGateCredentialError("MODEL_GATE_CREDENTIAL_REQUIRED")


def resolve_model_gate_key(
    environ: os._Environ | dict[str, str],
    env_file: str | Path | None = None,
    default_env_file: str | Path | None = None,
) -> str:
    """Return Model Gate API key; never log or include key material in errors."""
    if default_env_file is None:
        default_path = DEFAULT_ENV_FILE
    else:
        default_path = Path(default_env_file)

    from_environ = (environ.get("AI_CORE_API_KEY") or "").strip()
    if from_environ:
        _validate_key_length(from_environ)
        return from_environ

    selected: Path | None
    if env_file:
        selected = Path(env_file)
    elif default_path.is_file():
        selected = default_path
    else:
        selected = None

    if selected is None or not selected.is_file():
        raise ModelGateCredentialError("MODEL_GATE_CREDENTIAL_REQUIRED")

    variables = _read_dotenv_file(selected)
    gate_key = (variables.get("AI_CORE_API_KEY") or "").strip()
    usable = len(gate_key) >= MIN_KEY_LENGTH

    if any(name in variables for name in WEBHOOK_GATEWAY_ENV_NAMES) and not usable:
        raise ModelGateCredentialError("WEBHOOK_GATEWAY_KEY_REJECTED")

    _validate_key_length(gate_key)
    return gate_key


def _resolve_for_cli() -> str:
    env_file = os.environ.get("MIMO_ENV_FILE") or None
    return resolve_model_gate_key(os.environ, env_file=env_file, default_env_file=DEFAULT_ENV_FILE)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="runtime.mimo_gate_credential")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="Print presence status and exit 0/1")
    group.add_argument("--value", action="store_true", help="Print resolved key to stdout only")
    args = parser.parse_args(argv)

    try:
        key = _resolve_for_cli()
    except ModelGateCredentialError as exc:
        if args.value:
            print(exc.code, file=sys.stderr)
            return 1
        print("MODEL_GATE_CREDENTIAL=MISSING")
        return 1

    if args.check:
        print("MODEL_GATE_CREDENTIAL=PRESENT")
        return 0
    sys.stdout.write(key)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())