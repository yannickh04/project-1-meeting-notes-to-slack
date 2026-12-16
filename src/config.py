"""Environment-based configuration for Project 1."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping, Optional

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional in minimal test environments
    def load_dotenv(*_args: object, **_kwargs: object) -> bool:
        return False


load_dotenv()

ENV_DEFAULTS: dict[str, dict[str, int | float]] = {
    "dev": {
        "max_retries": 2,
        "request_timeout_sec": 15,
        "circuit_failure_threshold": 3,
        "circuit_recovery_sec": 30.0,
    },
    "staging": {
        "max_retries": 3,
        "request_timeout_sec": 25,
        "circuit_failure_threshold": 3,
        "circuit_recovery_sec": 45.0,
    },
    "prod": {
        "max_retries": 4,
        "request_timeout_sec": 30,
        "circuit_failure_threshold": 5,
        "circuit_recovery_sec": 60.0,
    },
}


@dataclass(frozen=True)
class Config:
    """Application configuration loaded from environment variables with per-env defaults."""

    environment: str = "dev"
    openai_api_key: str = ""
    cohere_api_key: str = ""
    slack_bot_token: str = ""
    slack_channel_id: str = ""

    openai_model: str = "gpt-4o-mini"
    cohere_model: str = "command-a-03-2025"
    reminder_timezone: str = "Europe/Berlin"

    daily_budget_usd: float = 1.00
    request_timeout_sec: int = 15
    max_retries: int = 2
    circuit_failure_threshold: int = 3
    circuit_recovery_sec: float = 30.0

    processed_ids_path: str = "data/processed_ids.json"
    output_record_path: str = "examples/output_record.json"
    failure_evidence_path: str = "examples/failure_evidence.json"

    @classmethod
    def from_env(cls, environ: Optional[Mapping[str, str]] = None) -> Config:
        """Build Config from environment variables applying environment-specific defaults."""
        env = environ if environ is not None else os.environ
        raw_env_name = (env.get("ENVIRONMENT") or env.get("APP_ENV") or "dev").strip().lower()
        environment = raw_env_name if raw_env_name in ENV_DEFAULTS else "dev"
        defaults = ENV_DEFAULTS[environment]

        return cls(
            environment=environment,
            openai_api_key=env.get("OPENAI_API_KEY", ""),
            cohere_api_key=env.get("COHERE_API_KEY", ""),
            slack_bot_token=env.get("SLACK_BOT_TOKEN", ""),
            slack_channel_id=env.get("SLACK_CHANNEL_ID", ""),
            openai_model=env.get("OPENAI_MODEL", "gpt-4o-mini"),
            cohere_model=env.get("COHERE_MODEL", "command-a-03-2025"),
            reminder_timezone=env.get("REMINDER_TIMEZONE", "Europe/Berlin"),
            daily_budget_usd=float(env.get("DAILY_BUDGET_USD", "1.00")),
            request_timeout_sec=int(
                env.get("REQUEST_TIMEOUT_SEC", str(defaults["request_timeout_sec"]))
            ),
            max_retries=int(env.get("MAX_RETRIES", str(defaults["max_retries"]))),
            circuit_failure_threshold=int(
                env.get("CIRCUIT_FAILURE_THRESHOLD", str(defaults["circuit_failure_threshold"]))
            ),
            circuit_recovery_sec=float(
                env.get("CIRCUIT_RECOVERY_SEC", str(defaults["circuit_recovery_sec"]))
            ),
            processed_ids_path=env.get("PROCESSED_IDS_PATH", "data/processed_ids.json"),
            output_record_path=env.get("OUTPUT_RECORD_PATH", "examples/output_record.json"),
            failure_evidence_path=env.get("FAILURE_EVIDENCE_PATH", "examples/failure_evidence.json"),
        )

    @property
    def is_gpt5_reasoning_model(self) -> bool:
        """Return True if the configured OpenAI model is a GPT-5 reasoning model."""
        return self.openai_model.startswith("gpt-5")


def load_config(environ: Optional[Mapping[str, str]] = None) -> Config:
    """Convenience loader returning a Config populated from environment variables."""
    return Config.from_env(environ)
