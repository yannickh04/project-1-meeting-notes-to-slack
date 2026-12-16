"""End-to-end CLI integration: Transcript JSON -> Bounded LLM -> Validated Slack Delivery."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import ValidationError

from src.budget import BudgetExceededError, TokenBudgetManager
from src.config import Config, load_config
from src.destination_client import SlackAPIError, SlackClient
from src.input_validation import (
    DuplicateSourceError,
    DuplicateStore,
    load_and_validate_input,
)
from src.llm_transform import (
    LLMProviderError,
    LLMTransformer,
    LLMTransformResult,
    LLMValidationError,
)
from src.output_validation import ground_extraction
from src.resilience import CircuitBreakerOpenError

logger = logging.getLogger("project1.integration")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def format_user_error(exc: BaseException) -> str:
    """Return a concise, user-facing error message without raw tracebacks or secrets."""
    if isinstance(exc, ValidationError):
        issues = []
        for err in exc.errors():
            loc = ".".join(str(part) for part in err.get("loc", ())) or "payload"
            issues.append(f"{loc}: {err.get('msg', 'invalid value')}")
        return "Input/output schema validation failed — " + "; ".join(issues)
    if isinstance(exc, DuplicateSourceError):
        return f"{exc} (already processed; skipped LLM and Slack calls)."
    if isinstance(exc, LLMValidationError):
        return f"LLM output failed contract validation (Slack not called): {exc}"
    if isinstance(exc, BudgetExceededError):
        return f"Budget guardrail triggered (Slack not called): {exc}"
    if isinstance(exc, CircuitBreakerOpenError):
        return f"Circuit breaker is OPEN; request blocked to protect downstream API: {exc}"
    if isinstance(exc, SlackAPIError):
        return f"Slack delivery failed: {exc}"
    return str(exc)


def record_failure_evidence(
    failure_path: Path,
    *,
    source_id: str,
    failed_stage: str,
    exc: BaseException,
    slack_called: bool,
) -> dict[str, Any]:
    """Append a structured failure evidence record to `failure_path`."""
    entry: dict[str, Any] = {
        "source_id": source_id,
        "failed_stage": failed_stage,
        "error_type": type(exc).__name__,
        "message": format_user_error(exc),
        "slack_called": slack_called,
        "recorded_at": _utc_now_iso(),
    }
    existing: list[dict[str, Any]] = []
    if failure_path.exists():
        try:
            loaded = json.loads(failure_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                existing = loaded
        except ValueError:
            existing = []
    existing.append(entry)
    _write_json(failure_path, existing)
    return entry


def _peek_source_id(input_path: Path) -> str:
    """Best-effort source_id lookup for failure evidence if InputPayload validation fails."""
    try:
        raw = json.loads(input_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and raw.get("source_id"):
            return str(raw["source_id"])
    except Exception:
        pass
    return "unknown"


def run_integration(
    input_path: str | Path,
    *,
    dry_run: bool = False,
    config: Optional[Config] = None,
    transformer: Optional[LLMTransformer] = None,
    slack_client: Optional[SlackClient] = None,
    duplicate_store: Optional[DuplicateStore] = None,
    budget_manager: Optional[TokenBudgetManager] = None,
    llm_response_path: Optional[str | Path] = None,
    output_record_path: Optional[str | Path] = None,
    failure_evidence_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Execute the 5-step bounded integration workflow and persist audit evidence."""
    cfg = config or load_config()
    in_path = Path(input_path)
    llm_out_path = Path(llm_response_path or "examples/llm_response.json")
    record_out_path = Path(output_record_path or cfg.output_record_path)
    fail_out_path = Path(failure_evidence_path or cfg.failure_evidence_path)
    store = duplicate_store or DuplicateStore(cfg.processed_ids_path)
    budget = budget_manager or TokenBudgetManager(daily_budget_usd=cfg.daily_budget_usd)

    # [1/5] Trust Boundary 1: Input Validation & Deduplication
    try:
        payload = load_and_validate_input(in_path)
    except (ValidationError, ValueError, OSError) as exc:
        source_id = _peek_source_id(in_path)
        record_failure_evidence(
            fail_out_path,
            source_id=source_id,
            failed_stage="input_validation",
            exc=exc,
            slack_called=False,
        )
        logger.error("[1/5] BLOCKED at input_validation: %s", format_user_error(exc))
        print(f"[1/5] BLOCKED at input_validation — {format_user_error(exc)}")
        raise

    try:
        store.check_not_duplicate(payload.source_id)
    except DuplicateSourceError as exc:
        record_failure_evidence(
            fail_out_path,
            source_id=payload.source_id,
            failed_stage="deduplication",
            exc=exc,
            slack_called=False,
        )
        logger.warning("[1/5] BLOCKED at deduplication: %s", format_user_error(exc))
        print(f"[1/5] BLOCKED at deduplication — {format_user_error(exc)}")
        raise

    channel_id = (
        payload.resolve_channel_id(cfg.slack_channel_id)
        if not dry_run
        else (payload.slack_channel_id or cfg.slack_channel_id or "DRY_RUN_CHANNEL")
    )
    logger.info("[1/5] Input validation & duplicate check OK (source_id=%s)", payload.source_id)
    print(f"[1/5] Input validation & duplicate check ... OK (source_id={payload.source_id})")

    # [2/5] Trust Boundary 2: Prompt Injection Isolation & Bounded LLM Extraction
    llm = transformer or LLMTransformer(cfg)
    try:
        llm_result: LLMTransformResult = llm.extract(payload.transcript_text)
    except (LLMValidationError, LLMProviderError, CircuitBreakerOpenError) as exc:
        record_failure_evidence(
            fail_out_path,
            source_id=payload.source_id,
            failed_stage="llm_extraction",
            exc=exc,
            slack_called=False,
        )
        logger.error("[2/5] BLOCKED at llm_extraction: %s", format_user_error(exc))
        print(f"[2/5] BLOCKED at llm_extraction — {format_user_error(exc)}")
        raise

    logger.info(
        "[2/5] LLM extraction OK (provider=%s, model=%s, response_id=%s, tokens=%d)",
        llm_result.provider_used,
        llm_result.model_snapshot,
        llm_result.response_id,
        llm_result.total_tokens,
    )
    print(
        f"[2/5] Bounded LLM extraction ... OK "
        f"(provider={llm_result.provider_used}, model={llm_result.model_snapshot}, "
        f"tokens={llm_result.total_tokens})"
    )

    # [3/5] Trust Boundary 3: Output Grounding, Schema & Daily Budget Check
    grounded_extraction, grounding_warnings = ground_extraction(
        llm_result.extraction,
        participants=payload.participants,
        transcript_text=payload.transcript_text,
    )
    for warning in grounding_warnings:
        logger.warning("[3/5] Grounding guardrail: %s", warning)

    try:
        budget.record_llm(
            model=llm_result.model_snapshot,
            input_tokens=llm_result.input_tokens,
            output_tokens=llm_result.output_tokens,
        )
    except BudgetExceededError as exc:
        record_failure_evidence(
            fail_out_path,
            source_id=payload.source_id,
            failed_stage="budget_check",
            exc=exc,
            slack_called=False,
        )
        logger.error("[3/5] BLOCKED at budget_check: %s", format_user_error(exc))
        print(f"[3/5] BLOCKED at budget_check — {format_user_error(exc)}")
        raise

    cost_summary = budget.get_summary()
    logger.info(
        "[3/5] Output grounding & budget OK (warnings=%d, cost=$%.6f / $%.2f)",
        len(grounding_warnings),
        cost_summary["total_cost_usd"],
        cfg.daily_budget_usd,
    )
    print(
        f"[3/5] Output grounding & budget check ... OK "
        f"(warnings={len(grounding_warnings)}, cost=${cost_summary['total_cost_usd']:.6f} / ${cfg.daily_budget_usd:.2f})"
    )

    # Save validated & grounded LLM response evidence
    llm_evidence = {
        "source_id": payload.source_id,
        "provider_used": llm_result.provider_used,
        "model_snapshot": llm_result.model_snapshot,
        "response_id": llm_result.response_id,
        "usage": {
            "input_tokens": llm_result.input_tokens,
            "output_tokens": llm_result.output_tokens,
            "total_tokens": llm_result.total_tokens,
        },
        "grounding_warnings": grounding_warnings,
        "extraction": grounded_extraction.model_dump(mode="json"),
    }
    _write_json(llm_out_path, llm_evidence)

    # [4/5] Trust Boundary 4: Resilient Slack Delivery (or Dry Run)
    if dry_run:
        output_record: dict[str, Any] = {
            "source_id": payload.source_id,
            "status": "dry_run",
            "processed_at": _utc_now_iso(),
            "provider_used": llm_result.provider_used,
            "model_snapshot": llm_result.model_snapshot,
            "response_id": llm_result.response_id,
            "cost_summary": cost_summary,
            "slack_post": None,
            "scheduled_reminders": [],
        }
        logger.info("[4/5] Slack delivery skipped (--dry-run)")
        print("[4/5] Slack delivery ... SKIPPED (--dry-run mode)")
    else:
        client = slack_client or SlackClient(
            bot_token=cfg.slack_bot_token,
            timeout_sec=cfg.request_timeout_sec,
            max_retries=cfg.max_retries,
        )
        try:
            delivery = client.deliver_extraction(
                channel_id=channel_id,
                source_id=payload.source_id,
                meeting_title=payload.meeting_title,
                meeting_date=payload.meeting_date,
                extraction=grounded_extraction,
                timezone_name=cfg.reminder_timezone,
            )
        except (SlackAPIError, CircuitBreakerOpenError) as exc:
            record_failure_evidence(
                fail_out_path,
                source_id=payload.source_id,
                failed_stage="slack_delivery",
                exc=exc,
                slack_called=True,
            )
            logger.error("[4/5] FAILED at slack_delivery: %s", format_user_error(exc))
            print(f"[4/5] FAILED at slack_delivery — {format_user_error(exc)}")
            raise

        # Mark processed even on partial_delivery so retries never double-post the main brief
        store.mark_processed(payload.source_id)
        if delivery.status == "partial_delivery":
            for failed_rem in delivery.scheduled_reminders:
                if failed_rem.skip_reason and failed_rem.skip_reason.startswith("schedule_failed:"):
                    record_failure_evidence(
                        fail_out_path,
                        source_id=payload.source_id,
                        failed_stage="slack_reminder",
                        exc=SlackAPIError(
                            f"Reminder failed for '{failed_rem.task}': {failed_rem.skip_reason}"
                        ),
                        slack_called=True,
                    )
        scheduled_count = sum(1 for r in delivery.scheduled_reminders if r.reminder_scheduled)
        logger.info(
            "[4/5] Slack delivery OK (channel=%s, ts=%s, reminders=%d/%d)",
            delivery.slack_post.channel,
            delivery.slack_post.ts,
            scheduled_count,
            len(delivery.scheduled_reminders),
        )
        print(
            f"[4/5] Slack delivery ... OK "
            f"(channel={delivery.slack_post.channel}, ts={delivery.slack_post.ts}, "
            f"reminders_scheduled={scheduled_count}/{len(delivery.scheduled_reminders)})"
        )

        output_record = {
            "source_id": payload.source_id,
            "status": delivery.status,
            "processed_at": _utc_now_iso(),
            "provider_used": llm_result.provider_used,
            "model_snapshot": llm_result.model_snapshot,
            "response_id": llm_result.response_id,
            "cost_summary": cost_summary,
            "slack_post": delivery.slack_post.model_dump(mode="json"),
            "scheduled_reminders": [
                r.model_dump(mode="json") for r in delivery.scheduled_reminders
            ],
        }

    # [5/5] Evidence Persistence
    _write_json(record_out_path, output_record)
    logger.info("[5/5] Evidence saved to %s and %s", llm_out_path, record_out_path)
    print(f"[5/5] Evidence saved -> {llm_out_path} & {record_out_path}")
    return output_record


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for Project 1 integration."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Meeting Transcripts to Slack Integration (Project 1)"
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to the input meeting transcript JSON file.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate input and run LLM extraction without posting to Slack.",
    )
    args = parser.parse_args(argv)

    try:
        run_integration(args.input, dry_run=args.dry_run)
        return 0
    except Exception as exc:
        print(f"ERROR: {format_user_error(exc)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
