"""Unit tests for config, transcript input validation, fixtures, and duplicate detection."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from src.config import Config, load_config
from src.input_validation import (
    DuplicateSourceError,
    DuplicateStore,
    InputPayload,
    is_duplicate,
    load_and_validate_input,
    mark_processed,
)
from src.output_validation import Priority

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_valid_transcript_fixture_passes_validation() -> None:
    """examples/input_valid.json validates cleanly and falls back to .env channel ID."""
    payload = load_and_validate_input(PROJECT_ROOT / "examples" / "input_valid.json")

    assert isinstance(payload, InputPayload)
    assert payload.source_id == "mtg-2026-12-14-002"
    assert payload.participants == ["Yannick", "Sarah"]
    assert payload.slack_channel_id is None
    assert payload.resolve_channel_id("C0ENVCHANNEL") == "C0ENVCHANNEL"


def test_explicit_channel_id_override_works() -> None:
    """When slack_channel_id is provided in the payload, it overrides the .env default."""
    payload = InputPayload(
        source_id="mtg-2026-12-14-override",
        meeting_title="Channel Override Test",
        meeting_date="2026-12-14",
        participants=["Yannick"],
        transcript_text="We decided to freeze scope for Project 1 and ship this week.",
        slack_channel_id="C0CUSTOM999",
    )

    assert payload.resolve_channel_id("C0ENVCHANNEL") == "C0CUSTOM999"


def test_missing_required_field_rejected_including_invalid_fixture() -> None:
    """Missing required fields (and examples/input_invalid.json) raise ValidationError."""
    with pytest.raises(ValidationError):
        load_and_validate_input(PROJECT_ROOT / "examples" / "input_invalid.json")

    with pytest.raises(ValidationError):
        InputPayload.model_validate(
            {
                "source_id": "mtg-2026-12-14-missing",
                # missing meeting_title
                "meeting_date": "2026-12-14",
                "participants": ["Yannick"],
                "transcript_text": "We decided to freeze scope for Project 1.",
            }
        )


def test_invalid_field_types_short_transcript_and_unknown_fields_rejected() -> None:
    """Invalid participants type, bad ISO date, too-short transcript, and extra fields are rejected."""
    with pytest.raises(ValidationError):
        InputPayload.model_validate(
            {
                "source_id": "mtg-2026-12-14-type",
                "meeting_title": "Type Check",
                "meeting_date": "14-12-2026",
                "participants": "Yannick",
                "transcript_text": "We decided to freeze scope for Project 1.",
            }
        )

    with pytest.raises(ValidationError, match="at least 20 characters"):
        InputPayload.model_validate(
            {
                "source_id": "mtg-2026-12-14-short",
                "meeting_title": "Short Transcript",
                "meeting_date": "2026-12-14",
                "participants": ["Yannick"],
                "transcript_text": "Too short.",
            }
        )

    with pytest.raises(ValidationError):
        InputPayload.model_validate(
            {
                "source_id": "mtg-2026-12-14-extra",
                "meeting_title": "Extra Field Check",
                "meeting_date": "2026-12-14",
                "participants": ["Yannick"],
                "transcript_text": "We decided to freeze scope for Project 1.",
                "unexpected_field": "not allowed",
            }
        )

    assert {p.value for p in Priority} == {"high", "medium", "low", "unknown"}


def test_duplicate_store_detects_and_persists_processed_source_ids(tmp_path: Path) -> None:
    """DuplicateStore and helper functions deterministically track processed source_ids."""
    store_file = tmp_path / "data" / "processed_ids.json"
    store = DuplicateStore(store_file)

    assert store.is_duplicate("mtg-2026-12-14-001") is False
    store.check_not_duplicate("mtg-2026-12-14-001")

    store.mark_processed("mtg-2026-12-14-001")
    assert store.is_duplicate("mtg-2026-12-14-001") is True
    assert is_duplicate("mtg-2026-12-14-001", store_path=store_file) is True

    with pytest.raises(DuplicateSourceError, match="Duplicate source_id"):
        store.check_not_duplicate("mtg-2026-12-14-001")

    mark_processed("mtg-2026-12-14-002", store_path=store_file)
    assert is_duplicate("mtg-2026-12-14-002", store_path=store_file) is True
    assert is_duplicate("mtg-2026-12-14-001", store_path=store_file) is True


def test_config_loads_env_vars_and_environment_specific_defaults() -> None:
    """Config.from_env applies dev/staging/prod defaults and respects env overrides."""
    dev_cfg = Config.from_env(
        {
            "ENVIRONMENT": "dev",
            "SLACK_BOT_TOKEN": "xoxb-dev",
            "SLACK_CHANNEL_ID": "CDEV123",
            "OPENAI_API_KEY": "sk-dev",
            "COHERE_API_KEY": "co-dev",
            "DAILY_BUDGET_USD": "2.50",
        }
    )
    assert dev_cfg.environment == "dev"
    assert dev_cfg.max_retries == 2
    assert dev_cfg.request_timeout_sec == 15
    assert dev_cfg.daily_budget_usd == 2.50
    assert dev_cfg.cohere_api_key == "co-dev"

    prod_cfg = load_config({"ENVIRONMENT": "prod"})
    assert prod_cfg.environment == "prod"
    assert prod_cfg.max_retries == 4
    assert prod_cfg.request_timeout_sec == 30
