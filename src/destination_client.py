"""Deterministic Slack formatting and resilient Slack Web API destination client."""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any, Callable, Optional
from zoneinfo import ZoneInfo

import requests
from pydantic import BaseModel, ConfigDict

from src.output_validation import ActionItem, LLMExtraction, Priority
from src.resilience import (
    CircuitBreaker,
    CircuitBreakerOpenError,
    exponential_backoff_with_jitter,
)

SLACK_POST_MESSAGE_URL = "https://slack.com/api/chat.postMessage"
SLACK_SCHEDULE_MESSAGE_URL = "https://slack.com/api/chat.scheduleMessage"
UNASSIGNED_OWNER_LABEL = "Unassigned (needs review)"
SKIPPED_REMINDER_FLAG = "[No valid due date — reminder skipped]"
DEFAULT_REMINDER_TIMEZONE = "Europe/Berlin"

__all__ = [
    "ActionItem",
    "LLMExtraction",
    "Priority",
    "ScheduledReminderResult",
    "SlackAPIError",
    "SlackClient",
    "SlackDeliveryResult",
    "SlackPostResult",
    "SlackRateLimitError",
    "SlackTransientError",
    "compute_due_reminder_timestamp",
    "format_task_brief",
    "normalize_owner",
]


class SlackAPIError(RuntimeError):
    """Non-retryable Slack Web API error (e.g., invalid_auth, channel_not_found, HTTP 4xx)."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        slack_error: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.slack_error = slack_error


class SlackTransientError(SlackAPIError):
    """Retryable Slack API failure (HTTP 5xx, network/timeout errors)."""


class SlackRateLimitError(SlackTransientError):
    """Retryable Slack HTTP 429 rate-limit error carrying Retry-After seconds."""

    def __init__(
        self,
        message: str,
        *,
        retry_after: float = 1.0,
        status_code: int = 429,
        slack_error: str = "ratelimited",
    ) -> None:
        super().__init__(message, status_code=status_code, slack_error=slack_error)
        self.retry_after = retry_after


class SlackPostResult(BaseModel):
    """Validated result of a Slack chat.postMessage API call."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    channel: str
    ts: str


class ScheduledReminderResult(BaseModel):
    """Result for a single action item's reminder scheduling decision."""

    model_config = ConfigDict(extra="forbid")

    task: str
    owner: str
    needs_owner_review: bool
    due_date: Optional[str] = None
    reminder_scheduled: bool
    scheduled_message_id: Optional[str] = None
    post_at: Optional[int] = None
    skip_reason: Optional[str] = None


class SlackDeliveryResult(BaseModel):
    """Aggregate result of posting a task brief and scheduling due-date reminders."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    status: str = "delivered"
    slack_post: SlackPostResult
    scheduled_reminders: list[ScheduledReminderResult]
    message_text: str


def normalize_owner(owner: Optional[str]) -> tuple[str, bool]:
    """Return display owner and `needs_owner_review` flag."""
    if owner is None or not owner.strip():
        return UNASSIGNED_OWNER_LABEL, True
    return owner.strip(), False


def compute_due_reminder_timestamp(
    due_date: Optional[str],
    *,
    now: Optional[datetime] = None,
    timezone_name: str = DEFAULT_REMINDER_TIMEZONE,
) -> Optional[int]:
    """Parse ISO YYYY-MM-DD and return Unix timestamp for 09:00 in `timezone_name` if strictly in the future.

    Returns None when `due_date` is None or when 09:00 in `timezone_name` on `due_date` is <= `now`.
    """
    if not due_date:
        return None

    parsed_date = datetime.strptime(due_date, "%Y-%m-%d").date()
    tz = ZoneInfo(timezone_name)

    if now is None:
        reference_now = datetime.now(tz)
    elif now.tzinfo is not None:
        reference_now = now.astimezone(tz)
    else:
        reference_now = now.replace(tzinfo=tz)

    scheduled_dt = datetime(
        year=parsed_date.year,
        month=parsed_date.month,
        day=parsed_date.day,
        hour=9,
        minute=0,
        second=0,
        tzinfo=tz,
    )
    if scheduled_dt <= reference_now:
        return None
    return int(scheduled_dt.timestamp())


def format_task_brief(
    *,
    source_id: str,
    meeting_title: str,
    meeting_date: str,
    extraction: LLMExtraction,
    now: Optional[datetime] = None,
    timezone_name: str = DEFAULT_REMINDER_TIMEZONE,
) -> str:
    """Deterministically format the Slack task brief with a `source_id` footer."""
    lines: list[str] = [
        f"*{meeting_title}* ({meeting_date})",
        f"*Summary:* {extraction.summary}",
        "",
        "*Decisions:*",
    ]
    if extraction.decisions:
        for decision in extraction.decisions:
            lines.append(f"• {decision}")
    else:
        lines.append("• None recorded")

    lines.append("")
    lines.append("*Action Items:*")
    if not extraction.action_items:
        lines.append("• None recorded")
    else:
        for item in extraction.action_items:
            owner_display, _ = normalize_owner(item.owner)
            post_at = compute_due_reminder_timestamp(
                item.due_date,
                now=now,
                timezone_name=timezone_name,
            )
            if post_at is not None:
                due_display = f"Due: {item.due_date} (09:00 {timezone_name})"
            else:
                due_display = SKIPPED_REMINDER_FLAG

            lines.append(
                f"• [{item.priority.value.upper()}] {item.task} — Owner: {owner_display} | {due_display}"
            )

    lines.append("")
    lines.append(f"_Traceability footer | source_id: `{source_id}`_")
    return "\n".join(lines)


def _parse_retry_after(headers: Any, default: float = 1.0) -> float:
    """Extract numeric Retry-After seconds from HTTP response headers."""
    raw_value = headers.get("Retry-After") if headers else None
    if raw_value is None:
        return default
    try:
        parsed = float(raw_value)
        return max(0.0, parsed)
    except (TypeError, ValueError):
        return default


class SlackClient:
    """Resilient Slack Web API client protected by CircuitBreaker and jittered retries."""

    def __init__(
        self,
        bot_token: str,
        *,
        timeout_sec: float = 15.0,
        max_retries: int = 3,
        base_delay: float = 0.5,
        circuit_breaker: Optional[CircuitBreaker] = None,
        session: Optional[requests.Session] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not bot_token or not bot_token.strip():
            raise ValueError("SLACK_BOT_TOKEN must be a non-empty string")
        self._bot_token = bot_token.strip()
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.circuit_breaker = circuit_breaker or CircuitBreaker()
        self._session = session or requests.Session()
        self._sleep_fn = sleep_fn

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._bot_token}",
            "Content-Type": "application/json; charset=utf-8",
        }

    def _post_json(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        """POST JSON to a Slack Web API endpoint with retry, rate-limit, and circuit-breaker handling."""
        endpoint_name = url.rsplit("/", 1)[-1]

        def _do_request() -> dict[str, Any]:
            try:
                response = self._session.post(
                    url,
                    headers=self._headers(),
                    json=payload,
                    timeout=self.timeout_sec,
                )
            except requests.RequestException as exc:
                raise SlackTransientError(
                    f"Network error calling Slack {endpoint_name}: {type(exc).__name__}"
                ) from exc

            status = response.status_code
            if status == 429:
                retry_after = _parse_retry_after(response.headers)
                raise SlackRateLimitError(
                    f"Slack rate limit hit on {endpoint_name} (HTTP 429, retry_after={retry_after}s)",
                    retry_after=retry_after,
                )
            if status >= 500:
                raise SlackTransientError(
                    f"Slack server error on {endpoint_name}: HTTP {status}",
                    status_code=status,
                )
            if status != 200:
                raise SlackAPIError(
                    f"Slack unexpected HTTP error on {endpoint_name}: HTTP {status}",
                    status_code=status,
                )

            try:
                data = response.json()
            except ValueError as exc:
                raise SlackAPIError(
                    f"Slack returned non-JSON body on {endpoint_name}",
                    status_code=status,
                ) from exc

            if not isinstance(data, dict) or data.get("ok") is not True:
                slack_err = data.get("error", "unknown_error") if isinstance(data, dict) else "invalid_payload"
                if slack_err == "ratelimited":
                    retry_after = _parse_retry_after(response.headers)
                    raise SlackRateLimitError(
                        f"Slack API rate limited on {endpoint_name}: {slack_err}",
                        retry_after=retry_after,
                        status_code=status,
                    )
                raise SlackAPIError(
                    f"Slack API rejected {endpoint_name}: ok={data.get('ok') if isinstance(data, dict) else None}, error={slack_err}",
                    status_code=status,
                    slack_error=str(slack_err),
                )

            return data

        return exponential_backoff_with_jitter(
            _do_request,
            max_retries=self.max_retries,
            base_delay=self.base_delay,
            retryable_exceptions=(SlackTransientError,),
            circuit_breaker=self.circuit_breaker,
            sleep_fn=self._sleep_fn,
        )

    def post_task_brief(
        self,
        *,
        channel_id: str,
        source_id: str,
        meeting_title: str,
        meeting_date: str,
        extraction: LLMExtraction,
        now: Optional[datetime] = None,
        timezone_name: str = DEFAULT_REMINDER_TIMEZONE,
    ) -> tuple[SlackPostResult, str]:
        """Post the formatted meeting brief to Slack `chat.postMessage` with a `source_id` footer."""
        message_text = format_task_brief(
            source_id=source_id,
            meeting_title=meeting_title,
            meeting_date=meeting_date,
            extraction=extraction,
            now=now,
            timezone_name=timezone_name,
        )
        data = self._post_json(
            SLACK_POST_MESSAGE_URL,
            {"channel": channel_id, "text": message_text},
        )
        post_result = SlackPostResult(
            ok=True,
            channel=str(data.get("channel", channel_id)),
            ts=str(data["ts"]),
        )
        return post_result, message_text

    def schedule_due_reminder(
        self,
        *,
        channel_id: str,
        source_id: str,
        meeting_title: str,
        item: ActionItem,
        now: Optional[datetime] = None,
        timezone_name: str = DEFAULT_REMINDER_TIMEZONE,
    ) -> ScheduledReminderResult:
        """Schedule a Slack reminder via `chat.scheduleMessage` if `due_date` is a valid future date."""
        owner_display, needs_owner_review = normalize_owner(item.owner)
        post_at = compute_due_reminder_timestamp(
            item.due_date,
            now=now,
            timezone_name=timezone_name,
        )

        if post_at is None:
            reason = "missing_due_date" if item.due_date is None else "past_due_date"
            return ScheduledReminderResult(
                task=item.task,
                owner=owner_display,
                needs_owner_review=needs_owner_review,
                due_date=item.due_date,
                reminder_scheduled=False,
                scheduled_message_id=None,
                post_at=None,
                skip_reason=reason,
            )

        reminder_text = (
            f"*Due-Date Reminder ({meeting_title})*\n"
            f"• [{item.priority.value.upper()}] {item.task}\n"
            f"• Owner: {owner_display} | Due: {item.due_date} (09:00 {timezone_name})\n"
            f"_source_id: `{source_id}`_"
        )
        data = self._post_json(
            SLACK_SCHEDULE_MESSAGE_URL,
            {
                "channel": channel_id,
                "post_at": post_at,
                "text": reminder_text,
            },
        )
        return ScheduledReminderResult(
            task=item.task,
            owner=owner_display,
            needs_owner_review=needs_owner_review,
            due_date=item.due_date,
            reminder_scheduled=True,
            scheduled_message_id=str(data["scheduled_message_id"]),
            post_at=post_at,
            skip_reason=None,
        )

    def deliver_extraction(
        self,
        *,
        channel_id: str,
        source_id: str,
        meeting_title: str,
        meeting_date: str,
        extraction: LLMExtraction,
        now: Optional[datetime] = None,
        timezone_name: str = DEFAULT_REMINDER_TIMEZONE,
    ) -> SlackDeliveryResult:
        """Post the task brief and schedule reminders; degrade gracefully to `partial_delivery` if a reminder fails."""
        post_result, message_text = self.post_task_brief(
            channel_id=channel_id,
            source_id=source_id,
            meeting_title=meeting_title,
            meeting_date=meeting_date,
            extraction=extraction,
            now=now,
            timezone_name=timezone_name,
        )
        reminders: list[ScheduledReminderResult] = []
        any_reminder_failed = False

        for item in extraction.action_items:
            try:
                reminders.append(
                    self.schedule_due_reminder(
                        channel_id=channel_id,
                        source_id=source_id,
                        meeting_title=meeting_title,
                        item=item,
                        now=now,
                        timezone_name=timezone_name,
                    )
                )
            except (SlackAPIError, CircuitBreakerOpenError) as exc:
                any_reminder_failed = True
                owner_display, needs_owner_review = normalize_owner(item.owner)
                reminders.append(
                    ScheduledReminderResult(
                        task=item.task,
                        owner=owner_display,
                        needs_owner_review=needs_owner_review,
                        due_date=item.due_date,
                        reminder_scheduled=False,
                        scheduled_message_id=None,
                        post_at=None,
                        skip_reason=f"schedule_failed: {exc}",
                    )
                )

        return SlackDeliveryResult(
            source_id=source_id,
            status="partial_delivery" if any_reminder_failed else "delivered",
            slack_post=post_result,
            scheduled_reminders=reminders,
            message_text=message_text,
        )
