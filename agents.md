# AGENTS.md — Project 1: Meeting Transcripts to Slack Integration

## 1. Project Purpose
Build a reliable, single-workflow Python integration that ingests a meeting transcript JSON file, performs **one bounded LLM extraction** (decisions, action items, owners, due dates, summary), validates the structured output, and delivers a task brief plus scheduled due-date reminders to a free Slack workspace via the Slack Web API (`chat.postMessage` and `chat.scheduleMessage`).

## 2. Active Scope (In Scope)
* Strict Pydantic schemas using Python `str, Enum` for fixed categorical fields (`Priority`: `"high"` | `"medium"` | `"low"` | `"unknown"` in `LLMExtraction`), enforcing `owner: Optional[str] = None` and `due_date: Optional[str] = None` (ISO `YYYY-MM-DD` or `None`).
* Transcript JSON input validation (`InputPayload`) with optional `slack_channel_id` defaulting to `SLACK_CHANNEL_ID` from `.env`.
* Primary bounded LLM extraction via OpenAI Responses API (`client.responses.parse(..., text_format=LLMExtraction)` reading `response.output_parsed`), strictly stateless (no `previous_response_id`), with model parameters configured cleanly via `Config` (`temperature=0` + fixed `seed` where supported for non-reasoning models like `gpt-4o-mini`; `reasoning={"effort": "minimal"}` + `text={"verbosity": "low"}` omitting `temperature` for GPT-5 reasoning models).
* Automatic fallback to Cohere (`COHERE_API_KEY`, `command-a-03-2025`) if OpenAI fails after retries or the Circuit Breaker is open, validating the raw Cohere JSON string through the exact same `LLMExtraction.model_validate_json(...)` Pydantic model.
* Auditability and cost logging: extract `provider_used` (`"openai"` | `"cohere"`), exact `model_snapshot` (`response.model`), `response_id` (`response.id`), and exact token counts from `response.usage` (`input_tokens`, `output_tokens`, `total_tokens`), passing exact tokens into `TokenBudgetManager` with deterministic cutoff on `DAILY_BUDGET_USD`.
* Resilient API wrappers (`exponential_backoff_with_jitter` and `CircuitBreaker` with Closed / Open / Half-Open states).
* Slack Web API client (`src/destination_client.py`) calling `chat.postMessage` (with `source_id` footer) and `chat.scheduleMessage` using `SLACK_BOT_TOKEN` (`xoxb-`).
* Local deduplication store (`data/processed_ids.json`) and full audit evidence logging in `examples/output_record.json`.
* Comprehensive `pytest` unit and integration tests covering the happy path, `client.responses.parse` + `Enum` enforcement, malformed JSON / missing field / invalid `Enum` rejection (confirming Slack is never called), OpenAI -> Cohere fallback validation, `TokenBudgetManager` cutoff, prompt-injection separation, and all required failure cases.

## 3. Out of Scope (Do NOT Build)
* **No audio / Whisper STT / offline WER scripts** (transcript JSON only).
* **No autonomous agents**, agent loops, or tool-calling orchestration.
* **No MCP** servers or clients.
* **No RAG**, vector databases, or embeddings.
* **No stateful multi-turn memory** (`previous_response_id` must never be passed).
* **No vision inputs, TTS, or scikit-learn models.**
* **No paid Slack Lists API** (`slackLists.*`) and **no legacy `reminders.add`**.
* **No web UI, frontend, or multi-tenant server/database** (CLI + local JSON files only).
* Do not add extra destination systems before the Slack happy path and all required failure tests pass.

## 4. System Contracts
`contracts.md` is the **single source of truth** for all input schemas, LLM JSON schemas, Slack payload formats, and failure rules. Never invent fields, relax enum constraints, or bypass Pydantic validation.

## 5. Engineering Standards
* **Single-Responsibility Modules:** Keep input validation (`input_validation.py`), LLM output schemas (`output_validation.py`), LLM calls (`llm_transform.py`), Slack formatting/API (`destination_client.py`), resilience (`resilience.py`), and cost tracking (`budget.py`) cleanly separated with zero duplicated models or helpers.
* **Strict `Enum` Validation:** Define `Priority(str, Enum)` in `src/output_validation.py` so invalid categorical values are rejected deterministically before any downstream Slack API call.
* **API Wrappers:** All external HTTP/SDK calls (OpenAI Responses API, Cohere, Slack) must go through dedicated wrapper classes with timeouts, jittered retries, and circuit breaker protection.
* **Prompt Injection Safety (Developer/User Hierarchy):** Place the third-person role definition, extraction instructions, one-shot/few-shot example, and anti-hallucination rules (never invent owners, due dates, or facts; return `null` when missing; repeat key constraints at the end for recency bias) strictly in `instructions` (or `{"role": "developer", ...}`). Pass ONLY raw `transcript_text` inside `input` (`{"role": "user", ...}`). Never interpolate transcript text or untrusted metadata into `instructions`.
* **Unified Failure Gate:** If either OpenAI or Cohere returns malformed JSON, missing required fields, or invalid `Enum` values, raise a clear validation error, save failure evidence, and STOP—never send unvalidated data to Slack.
* **Deterministic Ownership:** Keep IDs, deduplication, Unix timestamp math, `Unassigned (needs review)` fallbacks, exact token cost calculations, and `DAILY_BUDGET_USD` enforcement in deterministic Python—never in the LLM.

## 6. Repository Map
```text
project-1/
├── README.md                        # Setup, architecture, cost estimate, demo guide
├── agents.md                        # This file (coding agent instructions)
├── contracts.md                     # Input, LLM, Output, and Failure contracts
├── .env.example                     # Required env var names (NO secrets)
├── .gitignore                       # Ignores .env, .venv/, __pycache__, .pytest_cache, data/processed_ids.json
├── requirements.txt                 # Pinned Python dependencies
├── data/
│   └── processed_ids.json           # Local runtime duplicate store (gitignored)
├── src/
│   ├── config.py                    # Environment-based Config (dev/staging/prod, model params, DAILY_BUDGET_USD)
│   ├── resilience.py                # exponential_backoff_with_jitter & CircuitBreaker
│   ├── budget.py                    # TokenBudgetManager (exact LLM tokens + DAILY_BUDGET_USD cutoff)
│   ├── input_validation.py          # Pydantic InputPayload & DuplicateStore
│   ├── output_validation.py         # Pydantic Priority Enum, ActionItem, LLMExtraction
│   ├── destination_client.py        # Deterministic Slack formatter, date math & resilient SlackClient
│   ├── llm_transform.py             # OpenAI Responses API (responses.parse) -> Cohere fallback & prompt templates
│   └── integration.py               # CLI entrypoint orchestrating the end-to-end flow
├── examples/
│   ├── input_valid.json             # Valid transcript example (secret-free)
│   ├── input_invalid.json           # Invalid input example
│   ├── llm_response.json            # Saved valid LLM output
│   ├── output_record.json           # Saved Slack delivery evidence
│   └── failure_evidence.json        # Logged evidence for >= 2 failure cases
└── tests/
    ├── test_input_validation.py     # Unit tests for config, InputPayload, fixtures & DuplicateStore
    ├── test_destination_client.py   # Unit tests for resilience, Slack mapping & mocked SlackClient
    └── test_integration.py          # Mocked end-to-end happy path, LLM fallback & all required failure cases
```

## 7. Commands to Run & Test
```bash
# Create virtual environment with Python 3.11 or 3.12 (OpenSSL 3.x; avoid macOS Python 3.9/LibreSSL)
python3.11 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run all unit and integration tests (no live API calls required)
pytest -v

# Run the integration on a valid transcript
python -m src.integration --input examples/input_valid.json

# Run in dry-run / mock mode (validates and logs without posting to Slack)
python -m src.integration --input examples/input_valid.json --dry-run

# Trigger a validation failure case (blocked before LLM & Slack)
python -m src.integration --input examples/input_invalid.json
```

## 8. Rules for Handling Secrets
* Store all secrets in `.env` only: `OPENAI_API_KEY`, `COHERE_API_KEY`, `SLACK_BOT_TOKEN`, `SLACK_CHANNEL_ID`.
* Never hardcode keys, tokens, or real channel IDs in code, tests, or `examples/`.
* Never print or log API keys or Authorization headers in error messages or evidence files.
* Keep `.env.example` updated with placeholder values only.

## 9. Rules for Changing Files
* If a schema or contract changes, update `contracts.md` **first**, then update Pydantic models and tests.
* Make small, incremental changes—do not refactor unrelated modules in the same step.
* Run `pytest -v` after every code change and fix any failing tests before moving on.
* Never delete or overwrite `examples/` evidence files unless explicitly regenerating them.

## 10. Lessons Learned During Implementation (Clarifications)
* **Python Runtime:** Always use **Python 3.11 or 3.12 with OpenSSL 3.x** (never macOS's built-in Python 3.9/LibreSSL, which triggers `urllib3` warnings and can break HTTPS calls).
* **Cohere Fallback Model:** Cohere retired the legacy `command-r-plus` alias in September 2025; always use `command-a-03-2025` (verified against Cohere's live models endpoint).
* **Secret-Safe Channel Routing:** Keep `slack_channel_id` omitted in `examples/input_valid.json` so live runs default to `SLACK_CHANNEL_ID` from `.env` without risking committing real channel IDs.
* **Deterministic Grounding & Partial Delivery:** Verify extracted `owner`s against `participants` and `due_date`s against `transcript_text` in Python (sanitizing ungrounded values to `null`), schedule reminders in an explicit IANA timezone (`REMINDER_TIMEZONE=Europe/Berlin`), and record `partial_delivery` if a reminder fails after `chat.postMessage` succeeds so retries never double-post.

## 11. Definition of Done
- [x] `contracts.md`, `agents.md`, and `README.md` are complete and consistent.
- [x] Strict `Priority(str, Enum)` and `Optional` field constraints are enforced in `LLMExtraction`, and `InputPayload` validates transcript JSON with optional `slack_channel_id` defaulting to `.env`.
- [x] Primary extraction uses stateless OpenAI Responses API (`client.responses.parse(..., text_format=LLMExtraction)`) with strict `instructions` vs. `user` `input` prompt-injection separation and clean `Config` model parameters.
- [x] OpenAI failure or open Circuit Breaker triggers Cohere fallback (`command-a-03-2025`) validated through `LLMExtraction.model_validate_json(...)`.
- [x] Deterministic grounding (`owner` in `participants`, `due_date` in `transcript_text`), `Europe/Berlin` reminder scheduling, and `partial_delivery` handling are implemented.
- [x] Exact audit metadata (`provider_used`, `model_snapshot`, `response_id`, exact token counts) and `TokenBudgetManager` `DAILY_BUDGET_USD` enforcement are implemented and persisted in `examples/output_record.json`.
- [x] Happy path runs end-to-end for a transcript JSON, posting a task summary and scheduled reminder to Slack.
- [x] `pytest -v` passes (25/25 tests, 0 warnings) covering:
  1. Valid `client.responses.parse` extraction and `Enum` enforcement.
  2. Malformed JSON / missing required field / invalid `Enum` rejection (confirming Slack client is never called).
  3. OpenAI failure triggering Cohere fallback and passing through `LLMExtraction` validation.
  4. `TokenBudgetManager` budget-exceeded cutoff (`DAILY_BUDGET_USD`).
  5. Prompt-injection separation (verifying transcript text is only placed in `user` `input`, never in `instructions`).
  6. Deterministic owner/due-date grounding, `Europe/Berlin` timezone, `partial_delivery`, and all required failure cases in `contracts.md`.
- [x] Invalid data never reaches the Slack API.
- [x] `examples/` contains valid/invalid inputs, LLM output, Slack delivery evidence, and failure evidence logs for 4 failure cases.
- [x] Clean environment run (`pip install -r requirements.txt` with pinned versions + `pytest -v`) passes without errors.
