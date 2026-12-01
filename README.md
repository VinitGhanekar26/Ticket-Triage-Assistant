# Ticket Triage Assistant

A lightweight support-triage prototype built with **Python + Streamlit + SQLite** where an LLM summarizes customer support conversations and assigns a priority (`Low`, `Medium`, `High`, `Urgent`), backed by deterministic input validation, disposable-domain enrichment, a keyword safety-net, and a live IST-aware triage console.

---

## Table of Contents

1. [How to Run the Project (Step-by-Step)](#how-to-run-the-project-step-by-step)
2. [Key Capabilities](#key-capabilities)
3. [Architecture & Data Flow](#architecture--data-flow)
4. [Project Structure](#project-structure)
5. [SQLite Data Model](#sqlite-data-model)
6. [Triage Rules & Safety Design](#triage-rules--safety-design)
7. [Streamlit UI Guide](#streamlit-ui-guide)
8. [Environment Variables](#environment-variables)
9. [Tech Choices & Assumptions](#tech-choices--assumptions)
10. [Troubleshooting & Known Limitations](#troubleshooting--known-limitations)
11. [AI Usage Disclosure](#ai-usage-disclosure)

---

## How to Run the Project (Step-by-Step)

### Prerequisites
- **Python 3.10+** installed (`python --version`)
- A free-tier API key from **Groq** ([console.groq.com/keys](https://console.groq.com/keys)) or **Google Gemini** ([aistudio.google.com/apikey](https://aistudio.google.com/apikey)) *(optional—if omitted, the app still runs in fallback + keyword safety-net mode)*

### Step 1: Open the Project Directory
```powershell
cd "Ticket Triage Assistant"
```

### Step 2: Create and Activate a Virtual Environment
- **Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .venv\Scripts\Activate.ps1
  ```
  *(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first, then run `.venv\Scripts\Activate.ps1`.)*
- **Windows (Command Prompt / `cmd`):**
  ```bat
  python -m venv .venv
  .venv\Scripts\activate.bat
  ```
- **macOS / Linux:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```

### Step 3: Install Required Packages
```bash
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables (`.env`)
Copy `.env.example` to `.env`:
- **Windows (PowerShell):**
  ```powershell
  Copy-Item .env.example .env
  ```
- **macOS / Linux:**
  ```bash
  cp .env.example .env
  ```

Open `.env` and fill in your chosen free-tier provider:

- **Option A — Groq (recommended fast free tier):**
  ```dotenv
  LLM_PROVIDER=groq
  GROQ_API_KEY=gsk_your_actual_groq_key
  GROQ_MODEL=llama-3.1-8b-instant
  ```
- **Option B — Google Gemini:**
  ```dotenv
  LLM_PROVIDER=gemini
  GEMINI_API_KEY=AIza_your_actual_gemini_key
  GEMINI_MODEL=gemini-3.1-flash-lite
  ```

### Step 5: (Optional) Verify LLM & Service Setup
Run the built-in diagnostic check (uses a temporary DB so your main database stays untouched):
```bash
python diagnose.py
```

### Step 6: (Optional) Seed 8 Demo Tickets
Populate `triage.db` with realistic sample tickets (Urgent billing, hacked account, SSO outage, feature requests, etc.):
```bash
python seed_data.py
```
- Uses deterministic offline triage responses by default so it runs instantaneously without burning API rate limits.
- Pass `--live` to triage demo tickets using your configured LLM + Disify API: `python seed_data.py --live`
- Pass `--reset` to delete the existing SQLite database and re-seed cleanly: `python seed_data.py --reset`
- *(You can also click **Seed Demo Tickets** directly in the Streamlit sidebar.)*

### Step 7: Launch the Streamlit App
```bash
streamlit run app.py
```
Streamlit will start the local server and open the app in your browser at **`http://localhost:8501`**.  
Press **`Ctrl + C`** in the terminal when you want to stop the server.

### Step 8: Run Automated Tests
```bash
pytest -v
```
All tests in `tests/test_core.py` mock external network and LLM calls so they run offline and deterministically.

---

## Key Capabilities

- **Automated Ticket Triage**: Reads the full chronological support thread and outputs strict JSON with a concise summary (max 3 sentences), priority (`Low` / `Medium` / `High` / `Urgent`), and reasoning.
- **Free-Tier LLM Switching**: Supports **Groq** (`requests` to Chat Completions API) and **Google Gemini** (`google-genai` / `google-generativeai`), selectable via `LLM_PROVIDER` with automatic fallback model rotation.
- **Validation & Domain Enrichment**: Validates email syntax with `email-validator` and checks [Disify](https://www.disify.com/) (5s timeout) to flag `"ok"`, `"disposable"`, or `"unknown"` without blocking ticket creation on network failures.
- **Deterministic Keyword Safety-Net**: Scans customer-authored text (and subject) for high-risk keywords/typos (e.g., `"charged twice"`, `"hacked"`, `"fraud"`, `"refund"`, `"can't login"`) and upgrades under-classified priorities while marking `overridden by rule`.
- **Smart Reply Lifecycle**:
  - `Customer` replies reopen `Closed` tickets, re-run AI synthesis over the full thread, and update priority/summary.
  - `Agent` replies increment counts and emit notifications **without** re-running AI synthesis.
- **Outage & Parse Resilience**: Retries invalid JSON once, falls back safely to `Medium` (plus keyword safety-net) on outages, and preserves any earlier valid AI summary/priority if a later reply fails triage.
- **Systematic Real-Time UI (IST)**: Displays live **Present Time (IST)** and converts all ticket, reply, and notification timestamps to **Indian Standard Time (`UTC+05:30`)**, with optional 3-second auto-refresh across views.

---

## Architecture & Data Flow

```mermaid
flowchart TD
    UI["Streamlit Console (app.py)"] --> SVC["Service Layer (services.py)"]
    SVC --> VAL["Email & Disify Check (validators.py)"]
    SVC --> DB["SQLite Storage (db.py)"]
    SVC --> LLM["LLM Triage & Safety-Net (llm.py)"]
    LLM --> PROV["Groq HTTP API / Gemini SDK"]
```

### How Each Action Flows

1. **Create Ticket (`services.create_ticket`)**
   - Validates non-empty subject/message, valid `product_area`, and email syntax via `email-validator`.
   - Enforces the uniqueness rule (no duplicate `Open` ticket with the same email + subject).
   - Queries Disify (`5s` timeout) for `domain_flag` (`"ok"`, `"disposable"`, or `"unknown"` on error).
   - Inserts the ticket row and delegates the initial message to `add_reply()`.
2. **Add Reply (`services.add_reply`)**
   - **Deterministic step**: Saves the reply to `replies`, increments `reply_count`, updates `last_activity`, and reopens `Closed` tickets if `sender_type == "Customer"`.
   - **Conditional AI step**: Runs `llm.synthesize_ticket_triage()` **only** when `sender_type == "Customer"` (after releasing DB connections so slow network calls never lock SQLite).
   - **Notify step**: Logs a simulated agent alert (`oncall-triage@company.local`) with a 100-character snippet and persists it to `notifications`.

---

## Project Structure

| File | Purpose |
| :--- | :--- |
| `app.py` | Systematic 6-view Streamlit UI with 3-second live fragments and IST timestamps |
| `services.py` | Business workflows: `create_ticket()`, `add_reply()`, `close_ticket()`, `reopen_ticket()` |
| `db.py` | SQLite schema, WAL mode + busy timeout setup, and parameterized queries |
| `validators.py` | `email-validator` syntax checks and Disify disposable-domain lookup |
| `llm.py` | System prompt, few-shot rubric, Groq/Gemini callers, JSON retry, and keyword safety-net |
| `seed_data.py` | Idempotent script to populate 8 demo tickets (`--live` and `--reset` options supported) |
| `diagnose.py` | Standalone diagnostic script to inspect `.env`, provider calls, and end-to-end creation |
| `tests/test_core.py` | `pytest` unit/integration suite with mocked network and LLM calls |
| `requirements.txt` | Python dependencies |
| `.env.example` | Environment variable template (placeholders only; never commit `.env`) |
| `.gitignore` | Ignores `.env`, `*.db`, `__pycache__/`, virtual environments, and caches |

---

## SQLite Data Model

SQLite runs with `PRAGMA foreign_keys = ON`, `PRAGMA journal_mode = WAL`, and `BUSY_TIMEOUT_SECONDS = 30`.

- **`tickets`**
  - Core fields: `id`, `subject`, `customer_email`, `product_area` (`Billing`, `Bug`, `Feature Request`, `Account`), `status` (`Open`, `Closed`).
  - Triage fields: `priority` (`Low`, `Medium`, `High`, `Urgent`), `ai_summary`, `ai_reason`, `priority_overridden`, `override_reason`, `synthesis_cost` (cumulative approximate tokens).
  - Enrichment & tracking: `domain_flag` (`ok`, `disposable`, `unknown`), `reply_count`, `last_activity`, `created_at` (stored as UTC ISO-8601).
  - Constraint: Partial unique index `idx_unique_open_ticket` on `(LOWER(customer_email), LOWER(TRIM(subject))) WHERE status = 'Open'`.
- **`replies`**
  - `id`, `ticket_id` (FK $\rightarrow$ `tickets.id` with `ON DELETE CASCADE`), `sender_type` (`Customer`, `Agent`), `message`, `created_at`.
- **`notifications`**
  - `id`, `ticket_id` (FK $\rightarrow$ `tickets.id` with `ON DELETE CASCADE`), `ticket_subject`, `reply_snippet` (first 100 chars), `priority`, `assigned_agent`, `created_at`.

---

## Triage Rules & Safety Design

### Priority Rubric (LLM System Prompt)

| Priority | Criteria |
| :--- | :--- |
| **Urgent** | Money lost / double-charged / unauthorized payment, payment failure blocking all service, account hacked or locked out, security/data breach, full outage, legal or chargeback threats |
| **High** | Core feature broken with no workaround, unpaid wrong invoice amount, approaching hard deadline, angry repeat customer |
| **Medium** | Bug with a workaround, limited impact, minor/cosmetic issue, confusing setting |
| **Low** | Feature request, general how-to question, feedback, thanks, closing confirmation |

### Guardrails in Code (`llm.py` & `services.py`)

1. **Deterministic Keyword Safety-Net**: Scans only **subject + customer-authored messages** (ignoring agent replies so notes like *"no fraud found"* never trigger false positives). Raises priorities to `Urgent` or `High` when matched and sets `priority_overridden = 1`.
2. **No AI on Agent Replies**: Agent replies skip LLM synthesis to avoid token waste, added latency, and priority flip-flopping when no new customer information exists.
3. **Resilient Fallback**: Retries once on malformed JSON; if the provider errors or returns invalid output twice, falls back to `Medium` + keyword safety-net without dropping the reply, and keeps prior valid summaries intact on follow-up outages.

---

## Streamlit UI Guide

The top bar provides a **Live auto-refresh (3s)** toggle, a manual **Refresh** button, a live **Present Time (IST)** clock, and 4 real-time KPI cards (`Open Tickets`, `Urgent / High`, `Total Replies`, `Tokens Used`).

| View | What It Shows |
| :--- | :--- |
| **Tickets** | Searchable, filterable ticket queue (`Status`, `Priority`, `Area`, `Sort By`) with color badges, AI summary box, latest reply preview, and **Open Thread →** action |
| **Ticket Detail** | Live-updating metadata strip + chronological numbered thread (`Reply #1..N`, `Customer`/`Agent` pills, `Latest` tag, IST timestamps) paired with an isolated **Send Reply** form so typing is never interrupted by 3s polling |
| **Live Replies** | Global newest-first stream of every `Customer` and `Agent` reply across all tickets with full message text, search, sender/ticket filters, and **Open Thread →** links |
| **Create Ticket** | Validated ticket submission form displaying immediate `domain_flag`, `priority`, `synthesis_cost`, `Created (IST)`, and `AI Summary` |
| **Notifications** | Filterable real-time log of simulated agent alerts (`oncall-triage@company.local`) |
| **Metrics** | Token totals, average tokens per ticket, priority bar chart, `Customer` vs. `Agent` reply counts, and 1,000-ticket scale projection |

---

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | `gemini` | Active LLM backend: `groq` or `gemini` |
| `GROQ_API_KEY` | — | Groq free-tier API key (from `console.groq.com/keys`) |
| `GROQ_MODEL` | `llama-3.1-8b-instant` | Primary Groq model (rotates through `GROQ_PREFERRED_MODELS` on 429/5xx/retired models) |
| `GROQ_FALLBACK_MODELS` | — | Optional comma-separated list of Groq fallback model IDs |
| `GEMINI_API_KEY` | — | Google Gemini free-tier API key (from `aistudio.google.com/apikey`) |
| `GEMINI_MODEL` | `gemini-3.1-flash-lite` | Primary Gemini model (rotates through `DEFAULT_GEMINI_MODELS` on errors) |
| `GEMINI_FALLBACK_MODELS` | — | Optional comma-separated list of Gemini fallback model IDs |
| `DATABASE_PATH` | `triage.db` | Path to the SQLite database file |

---

## Tech Choices & Assumptions

- **Streamlit**: Zero frontend boilerplate with built-in forms, `@st.fragment` polling, chat-style threads, and metric charts—ideal for a time-boxed spike.
- **SQLite (`sqlite3`)**: Zero-config embedded relational database built into Python; natively enforces foreign keys and partial unique indexes.
- **Groq / Gemini Free Tier**: Fast, zero-cost inference behind a clean provider switch in `llm.py` (uses `requests` for Groq, `google-genai` when present with `google.generativeai` fallback for Gemini).
- **Hypothetical Assigned Agent**: Alerts target `oncall-triage@company.local`, emit via Python `logging`, and persist in SQLite `notifications` rather than sending real emails or Slack webhooks.
- **Email + Subject Uniqueness**: At most one `Open` ticket per `(customer_email, subject)` pair (case-insensitive, trimmed). Closed tickets remain as history so customers can open a new ticket later on the same subject, while reopening a conflicting Closed ticket is blocked.
- **Token Cost Estimate (`synthesis_cost`)**: Uses provider usage counts when returned (`usage.total_tokens` / `usage_metadata.total_token_count`), falling back to `round(len(text) / 4)`. Accumulates across all Customer-reply synthesis runs on each ticket.
- **Timestamps**: Stored internally as UTC ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`) for unambiguous sorting and converted to **IST (`UTC+05:30`)** in `app.py`.

---

## Troubleshooting & Known Limitations

### Diagnostic Tool (`diagnose.py`)
If AI summaries fall back unexpectedly, stop Streamlit (`Ctrl + C`) and run:
```bash
python diagnose.py
```
This checks loaded module versions, prints `.env` provider/key presence (without exposing secrets), executes a direct test call to `llm.synthesize_ticket_triage()`, and tests `services.create_ticket()` against a temporary database so your `triage.db` stays untouched.

### Known Limitations
- **Single-user prototype**: No authentication, RBAC, or multi-agent assignment routing.
- **SQLite concurrency**: Configured with WAL mode and a 30s busy timeout for local/spike workloads, not high-concurrency multi-server production traffic.
- **Keyword safety-net rigidity**: Phrase/regex rules ignore agent messages but cannot interpret negations inside customer text (e.g., *"this is not fraud"*).
- **Free-tier throttling**: Burst requests can hit provider RPM/TPM limits; when all retries/fallback models fail, the system gracefully falls back to `Medium` + keyword safety-net without losing replies.

---

## AI Usage Disclosure

AI coding assistants were used during this prototype spike to structure modules, refine prompt/UI/test code, and draft documentation. All behavior was reviewed and verified locally via automated `pytest` tests and Streamlit UI checks.
