"""Input contract validation (Pydantic) and source_id deduplication."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ConfigDict, field_validator

ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
DEFAULT_PROCESSED_IDS_PATH = Path("data/processed_ids.json")


class DuplicateSourceError(ValueError):
    """Raised when a source_id has already been processed."""


class InputPayload(BaseModel):
    """Strict transcript input contract matching contracts.md."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    meeting_title: str
    meeting_date: str
    participants: list[str]
    transcript_text: str
    slack_channel_id: Optional[str] = None

    @field_validator("source_id")
    @classmethod
    def validate_source_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("source_id must be a non-empty string")
        return cleaned

    @field_validator("meeting_title")
    @classmethod
    def validate_meeting_title(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("meeting_title must be non-empty")
        if len(cleaned) > 120:
            raise ValueError("meeting_title must be at most 120 characters")
        return cleaned

    @field_validator("meeting_date")
    @classmethod
    def validate_meeting_date(cls, value: str) -> str:
        if not ISO_DATE_RE.match(value):
            raise ValueError("meeting_date must be ISO 8601 YYYY-MM-DD")
        try:
            datetime.strptime(value, "%Y-%m-%d")
        except ValueError as exc:
            raise ValueError("meeting_date is not a valid calendar date") from exc
        return value

    @field_validator("participants")
    @classmethod
    def validate_participants(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("participants must be a non-empty list")
        cleaned = [name.strip() for name in value if isinstance(name, str) and name.strip()]
        if len(cleaned) != len(value):
            raise ValueError("participants must contain only non-empty strings")
        return cleaned

    @field_validator("transcript_text")
    @classmethod
    def validate_transcript_text(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 20:
            raise ValueError("transcript_text must be at least 20 characters")
        return cleaned

    @field_validator("slack_channel_id")
    @classmethod
    def validate_slack_channel_id(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    def resolve_channel_id(self, default_channel_id: str) -> str:
        """Return payload slack_channel_id if set, else fall back to default_channel_id from .env."""
        channel = self.slack_channel_id or default_channel_id.strip()
        if not channel:
            raise ValueError("No Slack channel ID provided in input payload or SLACK_CHANNEL_ID env var")
        return channel


def load_and_validate_input(input_path: str | Path) -> InputPayload:
    """Read a UTF-8 JSON file and validate it against InputPayload."""
    raw_data = json.loads(Path(input_path).read_text(encoding="utf-8"))
    return InputPayload.model_validate(raw_data)


class DuplicateStore:
    """Deterministic local JSON store tracking processed source_id values."""

    def __init__(self, store_path: str | Path = DEFAULT_PROCESSED_IDS_PATH) -> None:
        self.store_path = Path(store_path)

    def _load_ids(self) -> set[str]:
        if not self.store_path.exists():
            return set()
        data = json.loads(self.store_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return {str(item) for item in data}
        if isinstance(data, dict) and isinstance(data.get("processed_ids"), list):
            return {str(item) for item in data["processed_ids"]}
        return set()

    def is_duplicate(self, source_id: str) -> bool:
        """Return True if source_id has already been recorded as processed."""
        return source_id in self._load_ids()

    def check_not_duplicate(self, source_id: str) -> None:
        """Raise DuplicateSourceError if source_id was already processed."""
        if self.is_duplicate(source_id):
            raise DuplicateSourceError(f"Duplicate source_id: {source_id}")

    def mark_processed(self, source_id: str) -> None:
        """Persist source_id to the local JSON store."""
        ids = self._load_ids()
        ids.add(source_id)
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self.store_path.write_text(
            json.dumps({"processed_ids": sorted(ids)}, indent=2) + "\n",
            encoding="utf-8",
        )


def is_duplicate(
    source_id: str,
    store_path: str | Path = DEFAULT_PROCESSED_IDS_PATH,
) -> bool:
    """Helper function checking whether `source_id` already exists in the duplicate store."""
    return DuplicateStore(store_path).is_duplicate(source_id)


def mark_processed(
    source_id: str,
    store_path: str | Path = DEFAULT_PROCESSED_IDS_PATH,
) -> None:
    """Helper function recording `source_id` in the duplicate store."""
    DuplicateStore(store_path).mark_processed(source_id)
