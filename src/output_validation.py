"""Strict Pydantic schemas (with Python Enum) for validating bounded LLM output."""

from __future__ import annotations

import re
from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, field_validator

ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class Priority(str, Enum):
    """Allowed priority categories for extracted action items."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    UNKNOWN = "unknown"


class ActionItem(BaseModel):
    """Single structured action item extracted by the LLM."""

    model_config = ConfigDict(extra="forbid")

    task: str
    owner: Optional[str] = None
    due_date: Optional[str] = None
    priority: Priority

    @field_validator("task")
    @classmethod
    def validate_task(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("action item task must be a non-empty string")
        return cleaned

    @field_validator("owner")
    @classmethod
    def validate_owner(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("due_date")
    @classmethod
    def validate_due_date(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        if not ISO_DATE_RE.match(value):
            raise ValueError("due_date must be ISO 8601 YYYY-MM-DD or null")
        try:
            datetime.strptime(value, "%Y-%m-%d")
        except ValueError as exc:
            raise ValueError("due_date is not a valid calendar date") from exc
        return value


class LLMExtraction(BaseModel):
    """Strict bounded LLM extraction contract matching contracts.md."""

    model_config = ConfigDict(extra="forbid")

    summary: str
    decisions: list[str]
    action_items: list[ActionItem]

    @field_validator("summary")
    @classmethod
    def validate_summary(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("summary must be non-empty")
        if len(cleaned) > 300:
            raise ValueError("summary must be at most 300 characters")
        return cleaned


def ground_extraction(
    extraction: LLMExtraction,
    *,
    participants: list[str],
    transcript_text: str,
) -> tuple[LLMExtraction, list[str]]:
    """Deterministically verify LLM owners against participants and due_dates against transcript_text.

    Any unverified owner or ungrounded due_date is sanitized to None and reported in warnings.
    """
    valid_participants = {name.strip().lower() for name in participants if name.strip()}
    warnings: list[str] = []
    sanitized_items: list[ActionItem] = []

    for item in extraction.action_items:
        owner = item.owner
        due_date = item.due_date

        if owner is not None and owner.strip().lower() not in valid_participants:
            warnings.append(
                f"Owner '{owner}' for task '{item.task}' is not in participants; sanitized to null."
            )
            owner = None

        if due_date is not None and due_date not in transcript_text:
            warnings.append(
                f"Due date '{due_date}' for task '{item.task}' does not appear in transcript; sanitized to null."
            )
            due_date = None

        sanitized_items.append(
            item.model_copy(update={"owner": owner, "due_date": due_date})
        )

    sanitized = extraction.model_copy(update={"action_items": sanitized_items})
    return sanitized, warnings
