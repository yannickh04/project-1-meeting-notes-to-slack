"""Unit tests for API resilience helpers and Slack destination client (mocked HTTP only)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from src.destination_client import (
    SKIPPED_REMINDER_FLAG,
    SLACK_POST_MESSAGE_URL,
    SLACK_SCHEDULE_MESSAGE_URL,
    UNASSIGNED_OWNER_LABEL,
    ActionItem,
    LLMExtraction,
    Priority,
    SlackAPIError,
    SlackClient,
    SlackDeliveryResult,
    SlackTransientError,
    compute_due_reminder_timestamp,
)
from src.resilience import (
    CircuitBreaker,
    CircuitBreakerOpenError,
    CircuitState,
    exponential_backoff_with_jitter,
)


def _make_mock_response(
    status_code: int = 200,
    json_body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = headers or {}
    resp.json.return_value = json_body if json_body is not None else {}
    return resp


def test_successful_post_message_and_schedule_message_for_future_date() -> None:
    """Valid extraction posts brief with source_id footer and schedules future 09:00 reminder."""
    fixed_now = datetime(2026, 12, 14, 10, 0, 0, tzinfo=timezone.utc)
    expected_post_at = int(
        datetime(2026, 12, 16, 9, 0, 0, tzinfo=ZoneInfo("Europe/Berlin")).timestamp()
    )

    extraction = LLMExtraction(
        summary="Team aligned on freezing scope for Project 1.",
        decisions=["Freeze scope for Project 1"],
        action_items=[
            ActionItem(
                task="Finalize the Slack API wrapper",
                owner="Yannick",
                due_date="2026-12-16",
                priority=Priority.HIGH,
            )
        ],
    )

    mock_session = MagicMock()
    mock_session.post.side_effect = [
        _make_mock_response(
            200,
            {"ok": True, "channel": "C08EXAMPLE1", "ts": "1765708500.001200"},
        ),
        _make_mock_response(
            200,
            {"ok": True, "channel": "C08EXAMPLE1", "scheduled_message_id": "Q1298393284"},
        ),
    ]

    client = SlackClient(
        bot_token="xoxb-test-token",
        session=mock_session,
        sleep_fn=lambda _: None,
    )

    result = client.deliver_extraction(
        channel_id="C08EXAMPLE1",
        source_id="mtg-2026-12-14-002",
        meeting_title="Weekly Client Check-in",
        meeting_date="2026-12-14",
        extraction=extraction,
        now=fixed_now,
    )

    assert isinstance(result, SlackDeliveryResult)
    assert result.source_id == "mtg-2026-12-14-002"
    assert result.status == "delivered"
    assert result.slack_post.ok is True
    assert result.slack_post.channel == "C08EXAMPLE1"
    assert result.slack_post.ts == "1765708500.001200"
    assert "mtg-2026-12-14-002" in result.message_text

    assert len(result.scheduled_reminders) == 1
    reminder = result.scheduled_reminders[0]
    assert reminder.task == "Finalize the Slack API wrapper"
    assert reminder.owner == "Yannick"
    assert reminder.needs_owner_review is False
    assert reminder.reminder_scheduled is True
    assert reminder.scheduled_message_id == "Q1298393284"
    assert reminder.post_at == expected_post_at

    assert mock_session.post.call_count == 2
    post_call = mock_session.post.call_args_list[0]
    assert post_call.args[0] == SLACK_POST_MESSAGE_URL
    assert post_call.kwargs["json"]["channel"] == "C08EXAMPLE1"
    assert "mtg-2026-12-14-002" in post_call.kwargs["json"]["text"]

    schedule_call = mock_session.post.call_args_list[1]
    assert schedule_call.args[0] == SLACK_SCHEDULE_MESSAGE_URL
    assert schedule_call.kwargs["json"]["channel"] == "C08EXAMPLE1"
    assert schedule_call.kwargs["json"]["post_at"] == expected_post_at


def test_skip_schedule_for_null_and_past_due_dates_and_label_unassigned_owner() -> None:
    """Missing/past due dates skip chat.scheduleMessage and flag summary; null owner is labeled."""
    fixed_now = datetime(2026, 12, 14, 10, 0, 0, tzinfo=timezone.utc)

    extraction = LLMExtraction(
        summary="Follow-up items identified without future deadlines.",
        decisions=[],
        action_items=[
            ActionItem(
                task="Check the rate limit docs",
                owner=None,
                due_date=None,
                priority=Priority.UNKNOWN,
            ),
            ActionItem(
                task="Archive Q3 sprint notes",
                owner="Sarah",
                due_date="2026-12-10",
                priority=Priority.LOW,
            ),
        ],
    )

    mock_session = MagicMock()
    mock_session.post.return_value = _make_mock_response(
        200,
        {"ok": True, "channel": "C08EXAMPLE1", "ts": "1765708600.000100"},
    )

    client = SlackClient(
        bot_token="xoxb-test-token",
        session=mock_session,
        sleep_fn=lambda _: None,
    )

    result = client.deliver_extraction(
        channel_id="C08EXAMPLE1",
        source_id="mtg-2026-12-14-003",
        meeting_title="Docs Review",
        meeting_date="2026-12-14",
        extraction=extraction,
        now=fixed_now,
    )

    # Only chat.postMessage should be called; chat.scheduleMessage must be skipped for both items
    assert mock_session.post.call_count == 1
    assert mock_session.post.call_args_list[0].args[0] == SLACK_POST_MESSAGE_URL

    assert UNASSIGNED_OWNER_LABEL in result.message_text
    assert result.message_text.count(SKIPPED_REMINDER_FLAG) == 2

    assert len(result.scheduled_reminders) == 2
    first, second = result.scheduled_reminders

    assert first.owner == UNASSIGNED_OWNER_LABEL
    assert first.needs_owner_review is True
    assert first.due_date is None
    assert first.reminder_scheduled is False
    assert first.scheduled_message_id is None
    assert first.skip_reason == "missing_due_date"

    assert second.owner == "Sarah"
    assert second.needs_owner_review is False
    assert second.due_date == "2026-12-10"
    assert second.reminder_scheduled is False
    assert second.scheduled_message_id is None
    assert second.skip_reason == "past_due_date"


def test_slack_http_200_ok_false_invalid_auth_raises_clear_error() -> None:
    """Slack HTTP 200 with ok=false raises SlackAPIError immediately without leaking secrets."""
    secret_token = "xoxb-super-secret-token-do-not-leak"
    extraction = LLMExtraction(
        summary="Short sync.",
        decisions=[],
        action_items=[],
    )

    mock_session = MagicMock()
    mock_session.post.return_value = _make_mock_response(
        200,
        {"ok": False, "error": "invalid_auth"},
    )

    client = SlackClient(
        bot_token=secret_token,
        max_retries=3,
        session=mock_session,
        sleep_fn=lambda _: None,
    )

    with pytest.raises(SlackAPIError) as exc_info:
        client.post_task_brief(
            channel_id="C08EXAMPLE1",
            source_id="mtg-2026-12-14-004",
            meeting_title="Auth Test",
            meeting_date="2026-12-14",
            extraction=extraction,
        )

    assert exc_info.value.slack_error == "invalid_auth"
    assert "invalid_auth" in str(exc_info.value)
    assert secret_token not in str(exc_info.value)
    # Non-retryable auth error should not waste retries
    assert mock_session.post.call_count == 1


def test_http_500_triggers_retries_and_opens_circuit_breaker() -> None:
    """Repeated HTTP 500s retry with backoff, open the circuit breaker, and block subsequent calls."""
    extraction = LLMExtraction(
        summary="Incident post-mortem.",
        decisions=[],
        action_items=[],
    )

    mock_session = MagicMock()
    mock_session.post.return_value = _make_mock_response(500, {"ok": False})

    sleep_delays: list[float] = []
    now_monotonic = [100.0]
    breaker = CircuitBreaker(
        failure_threshold=3,
        recovery_timeout=60.0,
        clock=lambda: now_monotonic[0],
    )

    client = SlackClient(
        bot_token="xoxb-test-token",
        max_retries=3,
        base_delay=0.5,
        circuit_breaker=breaker,
        session=mock_session,
        sleep_fn=sleep_delays.append,
    )

    with pytest.raises(SlackTransientError) as exc_info:
        client.post_task_brief(
            channel_id="C08EXAMPLE1",
            source_id="mtg-2026-12-14-005",
            meeting_title="Outage Test",
            meeting_date="2026-12-14",
            extraction=extraction,
        )

    assert exc_info.value.status_code == 500
    # 3 failures hit failure_threshold=3, tripping the breaker after 2 sleeps
    assert mock_session.post.call_count == 3
    assert len(sleep_delays) == 2
    assert breaker.state == CircuitState.OPEN

    # Subsequent call while OPEN fails fast without hitting HTTP
    with pytest.raises(CircuitBreakerOpenError):
        client.post_task_brief(
            channel_id="C08EXAMPLE1",
            source_id="mtg-2026-12-14-005",
            meeting_title="Outage Test",
            meeting_date="2026-12-14",
            extraction=extraction,
        )
    assert mock_session.post.call_count == 3

    # Advance clock past recovery_timeout -> HALF_OPEN probe succeeds -> CLOSED
    now_monotonic[0] += 61.0
    mock_session.post.return_value = _make_mock_response(
        200,
        {"ok": True, "channel": "C08EXAMPLE1", "ts": "1765709000.000100"},
    )

    post_result, _ = client.post_task_brief(
        channel_id="C08EXAMPLE1",
        source_id="mtg-2026-12-14-005",
        meeting_title="Outage Test",
        meeting_date="2026-12-14",
        extraction=extraction,
    )
    assert post_result.ok is True
    assert breaker.state == CircuitState.CLOSED
    assert breaker.failure_count == 0


def test_http_429_rate_limit_honors_retry_after_and_recovers() -> None:
    """HTTP 429 rate limit retries using Retry-After header and succeeds once Slack recovers."""
    extraction = LLMExtraction(
        summary="Rate limit resilience check.",
        decisions=[],
        action_items=[],
    )

    mock_session = MagicMock()
    mock_session.post.side_effect = [
        _make_mock_response(429, {"ok": False, "error": "ratelimited"}, headers={"Retry-After": "2"}),
        _make_mock_response(200, {"ok": True, "channel": "C08EXAMPLE1", "ts": "1765709100.000200"}),
    ]

    sleep_delays: list[float] = []
    client = SlackClient(
        bot_token="xoxb-test-token",
        max_retries=2,
        base_delay=0.2,
        session=mock_session,
        sleep_fn=sleep_delays.append,
    )

    post_result, _ = client.post_task_brief(
        channel_id="C08EXAMPLE1",
        source_id="mtg-2026-12-14-006",
        meeting_title="Rate Limit Test",
        meeting_date="2026-12-14",
        extraction=extraction,
    )

    assert post_result.ok is True
    assert mock_session.post.call_count == 2
    assert len(sleep_delays) == 1
    assert sleep_delays[0] >= 2.0
    assert client.circuit_breaker.state == CircuitState.CLOSED


def test_strict_enum_and_due_date_helpers() -> None:
    """Invalid priority enum is rejected by Pydantic; local-time future date computes Unix ts."""
    with pytest.raises(ValidationError):
        ActionItem(task="Invalid priority", priority="urgent")  # type: ignore[arg-type]

    local_now = datetime(2026, 12, 14, 8, 59, 0)
    # Same day 09:00 Europe/Berlin is still in the future relative to 08:59 Europe/Berlin
    ts_future = compute_due_reminder_timestamp(
        "2026-12-14",
        now=local_now,
        timezone_name="Europe/Berlin",
    )
    assert ts_future is not None
    assert ts_future == int(
        datetime(2026, 12, 14, 9, 0, 0, tzinfo=ZoneInfo("Europe/Berlin")).timestamp()
    )

    # Same day 09:00 is in the past relative to 09:00
    assert (
        compute_due_reminder_timestamp(
            "2026-12-14",
            now=datetime(2026, 12, 14, 9, 0, 0),
            timezone_name="Europe/Berlin",
        )
        is None
    )


def test_exponential_backoff_with_jitter_helper_bounds() -> None:
    """Verify exponential_backoff_with_jitter retries transient errors and respects max_retries."""
    attempts = 0
    recorded_sleeps: list[float] = []

    def flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RuntimeError("transient")
        return "ok"

    result = exponential_backoff_with_jitter(
        flaky,
        max_retries=3,
        base_delay=1.0,
        retryable_exceptions=(RuntimeError,),
        sleep_fn=recorded_sleeps.append,
        rng=lambda lo, hi: hi,  # deterministic upper bound check
    )

    assert result == "ok"
    assert attempts == 3
    assert recorded_sleeps == [1.0, 2.0]


def test_partial_delivery_when_post_succeeds_but_reminder_fails() -> None:
    """If chat.postMessage succeeds but chat.scheduleMessage fails, status is partial_delivery."""
    fixed_now = datetime(2026, 12, 14, 10, 0, 0, tzinfo=ZoneInfo("Europe/Berlin"))
    extraction = LLMExtraction(
        summary="Scope frozen for Project 1.",
        decisions=["Freeze scope."],
        action_items=[
            ActionItem(
                task="Finalize wrapper",
                owner="Yannick",
                due_date="2026-12-21",
                priority=Priority.HIGH,
            )
        ],
    )

    mock_session = MagicMock()
    mock_session.post.side_effect = [
        _make_mock_response(200, {"ok": True, "channel": "C08EXAMPLE1", "ts": "1797411378.000100"}),
        _make_mock_response(200, {"ok": False, "error": "time_in_past"}),
    ]

    client = SlackClient(bot_token="xoxb-test-token", session=mock_session, sleep_fn=lambda _: None)
    result = client.deliver_extraction(
        channel_id="C08EXAMPLE1",
        source_id="mtg-2026-12-14-partial",
        meeting_title="Partial Failure Check",
        meeting_date="2026-12-14",
        extraction=extraction,
        now=fixed_now,
        timezone_name="Europe/Berlin",
    )

    assert result.status == "partial_delivery"
    assert result.slack_post.ok is True
    assert len(result.scheduled_reminders) == 1
    assert result.scheduled_reminders[0].reminder_scheduled is False
    assert result.scheduled_reminders[0].skip_reason is not None
    assert "schedule_failed:" in result.scheduled_reminders[0].skip_reason
    assert "time_in_past" in result.scheduled_reminders[0].skip_reason
