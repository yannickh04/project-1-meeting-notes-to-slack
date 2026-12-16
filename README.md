# Project 1: Meeting Transcripts to Slack Integration

A bounded, single-workflow Python integration that ingests a meeting transcript JSON file, extracts structured decisions and action items using one stateless LLM call, validates the output against strict Pydantic contracts, and posts a formatted task brief plus scheduled due-date reminders to Slack via the Slack Web API (`chat.postMessage` and `chat.scheduleMessage`).

## System Flow & Trust Boundaries

```text
[Source JSON (Meeting Transcript)]
   │
   ▼  Trust Boundary 1: Pydantic Input Validation & Deduplication
[Deterministic Ingestion]
   │
   ▼  Trust Boundary 2: Prompt Injection Isolation & Bounded LLM
[LLM Extraction: OpenAI Responses API -> Cohere Fallback (command-a-03-2025)]
   │
   ▼  Trust Boundary 3: Pydantic Output Validation & Budget Cap
[Deterministic Slack Formatter & Date Calculator]
   │
   ▼  Trust Boundary 4: Resilient Slack API Wrapper
[Slack Web API: chat.postMessage + chat.scheduleMessage]
   │
   ▼
[Local Evidence Store: examples/output_record.json + data/processed_ids.json]
```

See [contracts.md](contracts.md) for the complete Input, LLM, Output, and Failure Handling contracts, and [agents.md](agents.md) for project scope, lessons learned, and coding agent rules.

## Requirements & Setup

* **Python:** **3.11 or 3.12** with OpenSSL 1.1.1+ / OpenSSL 3.x (tested with **Python 3.11.18** + OpenSSL 3.6.5). Do not use macOS's built-in `/usr/bin/python3` (Python 3.9 + LibreSSL), as `urllib3` v2 warns and HTTPS calls can fail.

1. Create and activate a virtual environment with Python 3.11 or 3.12:
   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   ```
   *(If using Conda/Miniconda, e.g. `/opt/miniconda3/envs/bootcamp-env/bin/python3 -m venv .venv`.)*
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Configure environment variables (never commit `.env`):
   ```bash
   cp .env.example .env
   ```
   Fill in `OPENAI_API_KEY`, `COHERE_API_KEY`, `SLACK_BOT_TOKEN`, and `SLACK_CHANNEL_ID` inside `.env`.

## Running the Integration & Tests

```bash
# Run all 25 unit and mocked integration tests (no live credentials required)
pytest -v

# Run the full end-to-end workflow (validates, extracts via LLM, posts to Slack, saves evidence)
python -m src.integration --input examples/input_valid.json

# Run in dry-run mode (validates and runs LLM without posting to Slack)
python -m src.integration --input examples/input_valid.json --dry-run

# Trigger a validation failure case (blocked at Trust Boundary 1 before LLM & Slack)
python -m src.integration --input examples/input_invalid.json
```

## Day 5 Live Demo Sequence

Run these 3 steps in order to demonstrate the happy path and failure guardrails live:

```bash
# 1. Reset local duplicate store before the live demo
rm -f data/processed_ids.json

# 2. Happy path (validates -> OpenAI/Cohere extraction -> posts to Slack + schedules reminder)
python -m src.integration --input examples/input_valid.json

# 3. Failure cases (both blocked at Trust Boundary 1 before LLM & Slack)
python -m src.integration --input examples/input_valid.json     # Duplicate source_id blocked
python -m src.integration --input examples/input_invalid.json   # Missing/invalid fields blocked
```

## Saved Evidence (`examples/`)

* [examples/input_valid.json](examples/input_valid.json) — Valid transcript input fixture (secret-free; uses `SLACK_CHANNEL_ID` from `.env`).
* [examples/input_invalid.json](examples/input_invalid.json) — Invalid input fixture (bad date format, wrong `participants` type, missing `transcript_text`).
* [examples/llm_response.json](examples/llm_response.json) — Validated live LLM extraction with `provider_used`, `model_snapshot`, `response_id`, and exact token counts.
* [examples/output_record.json](examples/output_record.json) — Live Slack delivery record with `ts`, scheduled reminder (`Owner: Yannick`, `Due: 2026-12-21` at `09:00 Europe/Berlin`, `scheduled_message_id: Q0CSN2PA55M`), skipped unassigned reminder, and cost summary.
* [examples/failure_evidence.json](examples/failure_evidence.json) — Structured failure logs for 4 failure cases (`input_validation`, `deduplication`, malformed `llm_extraction` — all with `slack_called: false` — plus `slack_delivery` `invalid_auth`).

## Extras Included (Beyond Core Project 1 Scope)

* **Circuit Breaker & Jittered Retries (`src/resilience.py`):** Closed / Open / Half-Open circuit breaker plus `exponential_backoff_with_jitter` (with HTTP 429 `Retry-After` handling) protecting both LLM and Slack API calls.
* **Daily Token Budget Cap (`src/budget.py`):** `TokenBudgetManager` tracks exact input/output tokens and deterministically aborts before Slack if `DAILY_BUDGET_USD` is exceeded.
* **Automatic LLM Provider Fallback (`src/llm_transform.py`):** Falls back from OpenAI Responses API to Cohere (`command-a-03-2025`) on provider outages or open circuit, validating through the exact same `LLMExtraction` Pydantic model.

## Repository Map

```text
project-1/
├── README.md                        # Project overview, setup, run instructions, and file map
├── agents.md                        # Coding agent instructions, scope rules, and lessons learned
├── contracts.md                     # Input, LLM, Output, and Failure contracts
├── .env.example                     # Required environment variable names (no secrets)
├── .gitignore                       # Excludes .env, .venv/, caches, and runtime data
├── requirements.txt                 # Python dependencies
├── data/                            # Local runtime duplicate store (gitignored)
├── src/
│   ├── config.py                    # Environment-based Config (dev/staging/prod defaults)
│   ├── resilience.py                # exponential_backoff_with_jitter & CircuitBreaker
│   ├── budget.py                    # TokenBudgetManager (DAILY_BUDGET_USD cutoff)
│   ├── input_validation.py          # Pydantic InputPayload & DuplicateStore
│   ├── output_validation.py         # Pydantic Priority Enum, ActionItem, LLMExtraction
│   ├── destination_client.py        # Deterministic Slack formatting, date math & SlackClient
│   ├── llm_transform.py             # OpenAI Responses API -> Cohere fallback & prompt isolation
│   └── integration.py               # 5-step CLI orchestration, structured logging & evidence saving
├── examples/
│   ├── input_valid.json             # Valid transcript fixture (secret-free)
│   ├── input_invalid.json           # Invalid input fixture (rejected before API calls)
│   ├── llm_response.json            # Saved valid LLM output
│   ├── output_record.json           # Saved Slack delivery evidence
│   └── failure_evidence.json        # Saved failure evidence logs (>= 2 failure cases)
└── tests/
    ├── test_input_validation.py     # Input validation, config, fixtures & DuplicateStore tests
    ├── test_destination_client.py   # Resilience, Slack mapping & mocked SlackClient tests
    └── test_integration.py          # LLM extraction, fallback, budget, prompt-injection & failure tests
```
