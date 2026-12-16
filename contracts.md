# System Contracts: Meeting Transcripts to Slack Tasks

## 1. System Overview & Trust Boundaries

This integration connects unstructured meeting transcript JSON payloads to a free Slack workspace using a single bounded LLM transformation.

```text
[Source JSON (Meeting Transcript)]
   │
   ▼  (Trust Boundary 1: Pydantic Input Validation & Deduplication)
[Deterministic Ingestion]
   │
   ▼  (Trust Boundary 2: Prompt Injection Isolation & Bounded LLM)
[LLM Extraction (OpenAI Responses API primary -> Cohere fallback)]
   │
   ▼  (Trust Boundary 3: Pydantic Output Validation & Budget Check)
[Deterministic Slack Formatter & Date Calculator]
   │
   ▼  (Trust Boundary 4: Resilient Slack API Wrapper)
[Slack Web API: chat.postMessage + chat.scheduleMessage]
   │
   ▼
[Local Evidence Store: examples/output_record.json + data/processed_ids.json]
```

### Separation of Responsibilities
* **Deterministic Python Code:** Strict Pydantic + `Enum` schema validation, `source_id` deduplication, channel fallback (`SLACK_CHANNEL_ID` from `.env`), relative-to-Unix timestamp math for Slack reminders, missing-field fallbacks (`Unassigned (needs review)`), retry/circuit-breaker logic, exact token cost tracking, and `DAILY_BUDGET_USD` enforcement.
* **Bounded LLM:** Single stateless language extraction and summarization call only (decisions, action items, owners, explicit due dates, and a 2-sentence summary). No autonomous agents, MCP, RAG, stateful multi-turn memory (`previous_response_id`), vision inputs, TTS, or scikit-learn models.

### Measurable Success Criteria
* **Zero invalid deliveries:** 100% of malformed inputs, invalid LLM outputs, and bad `Priority` enum values are blocked before calling the Slack API (`0` invalid payloads reach Slack).
* **100% duplicate protection:** Re-submitting any previously processed `source_id` is rejected deterministically via `data/processed_ids.json` with `0` downstream LLM or Slack calls.
* **Full traceability:** Every Slack task brief includes its `source_id` footer and produces a persisted evidence record linking `source_id`, LLM metadata, Slack `ts`, and `scheduled_message_id`s.
* **Cost & reliability bounds:** Exact per-run token cost stays within `DAILY_BUDGET_USD` (default `$1.00`), transient Slack/LLM errors retry with exponential backoff + jitter, and repeated failures trip the Circuit Breaker.
* **Automated verification:** 100% of unit and mocked integration tests pass via `pytest -v` in a clean environment with no live API calls required.

---

## 2. Input Contract

* **Source System:** Local JSON event payload representing exported meeting notes or a meeting transcript.
* **Format:** UTF-8 JSON file (e.g., `examples/input_valid.json`).

### Schema (`InputPayload` Pydantic Model)
| Field | Type | Required | Rules & Allowed Values |
| :--- | :--- | :--- | :--- |
| `source_id` | `string` | Yes | Non-empty unique identifier (e.g., `mtg-2026-12-14-002`). Used for deduplication and traceability. |
| `meeting_title` | `string` | Yes | Non-empty string, max 120 characters. |
| `meeting_date` | `string` | Yes | ISO 8601 date (`YYYY-MM-DD`). |
| `participants` | `list[string]` | Yes | Non-empty list of non-empty participant names. |
| `transcript_text` | `string` | Yes | Non-empty meeting transcript string (min 20 characters). |
| `slack_channel_id` | `Optional[str]` | No | Optional target Slack channel ID override (e.g., `C0123456789`). Defaults to `SLACK_CHANNEL_ID` from `.env` when omitted. |

### Example Valid Input (`examples/input_valid.json`)
```json
{
  "source_id": "mtg-2026-12-14-002",
  "meeting_title": "Weekly Client Check-in",
  "meeting_date": "2026-12-14",
  "participants": ["Yannick", "Sarah"],
  "transcript_text": "We decided to freeze scope for Project 1. Yannick will finalize the Slack API wrapper by 2026-12-16. Someone should also check the rate limit docs, no deadline yet."
}
```

### Example Invalid Input (`examples/input_invalid.json`, Rejected Before API Calls)
```json
{
  "source_id": "mtg-2026-12-14-bad",
  "meeting_title": "Broken Payload",
  "meeting_date": "14-12-2026",
  "participants": "Yannick"
}
```
*Rejection reasons:* `meeting_date` is not ISO `YYYY-MM-DD`, `participants` is not a list, and required `transcript_text` is missing.

---

## 3. LLM Contract

* **Task:** Extract structured decisions, action items, owners, explicit due dates, and a concise summary from `transcript_text`.
* **Primary Provider & Parameters (`OpenAI` Responses API):**
  * Call `client.responses.parse(..., text_format=LLMExtraction)` (not legacy Chat Completions JSON mode) and read the validated Pydantic object from `response.output_parsed`.
  * **Stateless only:** Never pass `previous_response_id`.
  * **Model-specific configuration via `Config`:**
    * Non-reasoning models (e.g., `gpt-4o-mini`): set `temperature=0` (and fixed `seed` where supported).
    * GPT-5 reasoning models: set `reasoning={"effort": "minimal"}` and `text={"verbosity": "low"}` (and omit `temperature`).
  * Wrapped with exponential backoff + jitter and a Circuit Breaker.
* **Fallback Provider & Unified Validation (`Cohere`):**
  * If OpenAI fails after retries or its Circuit Breaker is open, automatically fall back to `Cohere` (`command-a-03-2025`, authenticated via `COHERE_API_KEY`).
  * Validate the raw Cohere JSON string through the exact same `LLMExtraction.model_validate_json(...)` Pydantic model.
  * If either provider returns malformed JSON, missing required fields, or invalid `Enum` values, raise a clear validation error, persist failure evidence, and STOP—never send unvalidated data to Slack.
* **Prompt Design & Role Hierarchy Rules:**
  * Place the third-person role definition, extraction instructions, 1–2 few-shot examples (demonstrating missing owners and missing due dates), and anti-hallucination rules (never invent owners, due dates, or facts; return `null` when missing; repeat key constraints at the end for recency bias) strictly in `instructions` (or `{"role": "developer", ...}`).
  * **Prompt Injection Guardrail:** Pass ONLY the raw `transcript_text` inside `input` (`{"role": "user", ...}`). Never interpolate transcript text or untrusted metadata into `instructions`.
* **Context Received by LLM:** Only the raw `transcript_text` in the `user` `input` message (never Slack tokens, channel IDs, or internal file paths, and never interpolated into `instructions`).

### Required LLM Output JSON Schema (`LLMExtraction` Pydantic Model)
| Field | Type | Required | Rules & Allowed Values |
| :--- | :--- | :--- | :--- |
| `summary` | `string` | Yes | Max 2 sentences (max 300 chars). |
| `decisions` | `list[string]` | Yes | List of explicit decisions, or `[]` if none. |
| `action_items` | `list[ActionItem]` | Yes | List of task objects, or `[]` if none. |
| `action_items[].task` | `string` | Yes | Concrete action description. |
| `action_items[].owner` | `Optional[str] = None` | Yes | Must match a stated name or be `null`. |
| `action_items[].due_date` | `Optional[str] = None` | Yes | ISO `YYYY-MM-DD` if explicitly stated, else `null`. |
| `action_items[].priority` | `Priority(str, Enum)` | Yes | Strict Python `str, Enum`: `"high"`, `"medium"`, `"low"`, `"unknown"`. |

### Response Auditability & Cost Metadata
Every LLM call must extract and return exact audit metadata from the API response:
* `provider_used`: `"openai"` | `"cohere"`
* `model_snapshot`: exact `response.model` string returned by the API
* `response_id`: exact `response.id` string returned by the API
* `usage`: exact token counts from `response.usage` (`input_tokens`, `output_tokens`, `total_tokens`)

All exact token counts are passed into `TokenBudgetManager`, which deterministically aborts execution if `DAILY_BUDGET_USD` is exceeded.

### Anti-Hallucination & Missing-Data Rules
* **Must NOT invent:** `owner`, `due_date`, or unstated decisions.
* **When information is missing:** Return `null` for `owner` or `due_date`, `"unknown"` for `priority`, and `[]` for empty lists.

---

## 4. Output Contract (Slack Web API)

* **Destination System:** Free Slack Workspace via Bot Token (`SLACK_BOT_TOKEN=xoxb-...`, scope `chat:write`).
* **Channel Resolution:** Use `InputPayload.slack_channel_id` if provided, otherwise fall back to `SLACK_CHANNEL_ID` from `.env`.
* **Request Methods:**
  1. `POST https://slack.com/api/chat.postMessage` — Posts the formatted meeting summary, decisions, action items, and a `source_id` traceability footer to the resolved Slack channel.
  2. `POST https://slack.com/api/chat.scheduleMessage` — Schedules a reminder message for each action item with a valid future `due_date`.

### Deterministic Delivery Rules
* **Grounding Guardrail (Anti-Hallucination):** Before formatting or calling Slack, deterministic Python verifies that each `owner` matches a name in `InputPayload.participants` (case-insensitive) and that each `due_date` string literally appears in `InputPayload.transcript_text`. Any unverified `owner` or ungrounded `due_date` is sanitized to `null` with a logged warning so hallucinations never reach Slack.
* If `owner` is `null` -> format as `Unassigned (needs review)` and set `needs_owner_review: true`.
* If `due_date` is `null` or in the past (`<= now`) -> skip `chat.scheduleMessage`, set `reminder_scheduled: false`, and note `[No valid due date — reminder skipped]` in the Slack post.
* If `due_date` is in the future -> compute Unix timestamp `post_at` for **09:00 `Europe/Berlin`** (configurable via `REMINDER_TIMEZONE` using Python's `zoneinfo.ZoneInfo`) on `due_date` and call `chat.scheduleMessage`.
* **Partial Failure Policy:** If `chat.postMessage` succeeds (the brief is live in Slack) but `chat.scheduleMessage` fails for one or more items, the integration records `reminder_scheduled: false` with `skip_reason: "schedule_failed: <error>"`, sets overall `status: "partial_delivery"`, logs the failure to `examples/failure_evidence.json`, and still marks `source_id` processed so retries never double-post the main brief.

### Example Valid Output Evidence (`examples/output_record.json`)
```json
{
  "source_id": "mtg-2026-12-14-002",
  "status": "delivered",
  "processed_at": "2026-12-14T10:35:00Z",
  "provider_used": "openai",
  "model_snapshot": "gpt-4o-mini-2024-07-18",
  "response_id": "resp_01EXAMPLE123",
  "cost_summary": {
    "llm_input_tokens": 312,
    "llm_output_tokens": 118,
    "llm_total_tokens": 430,
    "llm_cost_usd": 0.000118,
    "total_cost_usd": 0.000118
  },
  "slack_post": {
    "ok": true,
    "channel": "C08EXAMPLE1",
    "ts": "1765708500.001200"
  },
  "scheduled_reminders": [
    {
      "task": "Finalize the Slack API wrapper",
      "owner": "Yannick",
      "needs_owner_review": false,
      "due_date": "2026-12-16",
      "reminder_scheduled": true,
      "scheduled_message_id": "Q1298393284"
    },
    {
      "task": "Check the rate limit docs",
      "owner": "Unassigned (needs review)",
      "needs_owner_review": true,
      "due_date": null,
      "reminder_scheduled": false,
      "scheduled_message_id": null
    }
  ]
}
```

### Example Rejected Output (Blocked Before Reaching Slack)
```json
{
  "summary": "Quick sync.",
  "action_items": [
    {
      "task": "Ship wrapper",
      "owner": "Yannick",
      "due_date": "next Tuesday",
      "priority": "urgent"
    }
  ]
}
```
*Rejection reasons:* Missing required top-level `decisions` field, `due_date` is not ISO `YYYY-MM-DD`, and `priority: "urgent"` is not in allowed enum `["high", "medium", "low", "unknown"]`.

---

## 5. Required Failure Handling

| Failure Case | Detection Mechanism | System Behavior |
| :--- | :--- | :--- |
| **1. Missing required input field** | Pydantic `InputPayload` validation | Abort immediately; log structured error; no API calls made. |
| **2. Invalid input type / date format** | Pydantic type & ISO date validator | Abort immediately; return clear field-level error message. |
| **3. LLM returns non-JSON / malformed JSON** | `responses.parse` failure or `LLMExtraction.model_validate_json(...)` `ValidationError` | If primary OpenAI fails after retries (or circuit breaker is open), fall back to Cohere; if validation fails on either provider, raise a clear validation error, save failure evidence, and STOP. Never call Slack. |
| **4. LLM output missing field / invalid `Enum`** | Pydantic `LLMExtraction` validation (`Priority` enum & field checks) | Reject payload immediately; log exact validation error and save failure evidence; STOP and never call Slack. |
| **5. Destination Slack API failure** | HTTP status != 200 or `response.json()["ok"] is not True` | Retry transient errors (`429`/`5xx`) with exponential backoff + jitter; trip Circuit Breaker after threshold; save error evidence. |
| **6. Duplicate `source_id`** | Lookup in local `data/processed_ids.json` | Reject immediately with `"Duplicate source_id"` message; skip LLM and Slack calls. |
| **7. Daily budget exceeded** | `TokenBudgetManager` check against `DAILY_BUDGET_USD` | Abort deterministically once exact LLM token cost exceeds `DAILY_BUDGET_USD`; save failure evidence and never call Slack. |
