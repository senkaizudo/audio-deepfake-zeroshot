"""Shared constants and secret loading helpers.

Secrets should live in `.env` or the process environment, not in tracked YAML.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"
HF_TOKEN_KEYS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")


def clean_secret(value: Optional[str]) -> Optional[str]:
    """Normalize a secret value read from `.env`, env vars, or a prompt."""
    if not value:
        return None
    value = value.strip().strip('"').strip("'")
    return value or None


def dotenv_values(path: Path = ENV_FILE) -> dict[str, str]:
    """Read simple KEY=value entries from a dotenv file."""
    values: dict[str, str] = {}
    if not path.exists():
        return values

    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = clean_secret(value) or ""
    return values


def get_config_value(*keys: str, default: Optional[str] = None) -> Optional[str]:
    """Return the first matching value from env vars, then `.env`."""
    for key in keys:
        value = clean_secret(os.environ.get(key))
        if value:
            return value

    env_file_values = dotenv_values()
    for key in keys:
        value = clean_secret(env_file_values.get(key))
        if value:
            return value

    return default


def get_hf_token() -> Optional[str]:
    """Return the configured Hugging Face token, if present."""
    return get_config_value(*HF_TOKEN_KEYS)


def set_hf_token_env(token: Optional[str] = None) -> Optional[str]:
    """Set Hugging Face token aliases in the process environment."""
    token = clean_secret(token) or get_hf_token()
    if not token:
        return None
    for key in HF_TOKEN_KEYS:
        os.environ[key] = token
    return token
