"""LLM triage synthesis, strict JSON parsing, and deterministic keyword safety-net."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import requests
from dotenv import load_dotenv

# Load .env from the project folder regardless of the current working directory.
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env", override=False)

logger = logging.getLogger(__name__)

VALID_PRIORITIES: tuple[str, ...] = ("Low", "Medium", "High", "Urgent")
PRIORITY_RANK: dict[str, int] = {
    "Low": 1,
    "Medium": 2,
    "High": 3,
    "Urgent": 4,
}

FALLBACK_SUMMARY = "AI triage result failed; fallback priority applied."
FALLBACK_REASON = "Fallback applied after LLM error or invalid JSON response."

# ---------------------------------------------------------------------------
# Deterministic keyword safety-net (applied to customer-authored text only)
# ---------------------------------------------------------------------------
URGENT_KEYWORDS: tuple[str, ...] = (
    "charged twice",
    "double charged",
    "double-charged",
    "hacked",
    "fraud",
    "unauthorized",
    "data breach",
    "security breach",
    "lawsuit",
    "legal threat",
    "attorney",
    "suing",
    "account locked",
    "locked out",
    "full outage",
    "complete outage",
    "payment failed",
)

HIGH_KEYWORDS: tuple[str, ...] = (
    "refund",
    "refunds",
    "chargeback",
    "billing error",
    "overcharged",
    "can't login",
    "cannot login",
    "can't log in",
    "cannot log in",
    "unable to login",
    "unable to log in",
)

# Regex patterns catch wording variants and typos that exact phrases miss,
# e.g. "charged me twice", "chrged twice", "double charge", "fraudulent".
_URGENT_PATTERN_SOURCES: tuple[str, ...] = (
    r"ch(?:a)?r?ge?d\s+(?:me\s+|us\s+|my\s+card\s+)?(?:twice|two\s+times|2\s+times|double|again)",
    r"(?:twice|two\s+times|double)\s+(?:the\s+)?(?:payment|charge|charges|money)",
    r"double[\s-]?charge[d]?",
    r"unauthori[sz]ed",
    r"data\s+breach",
    r"\bhack(?:ed|ing)?\b",
    r"\bfraud(?:ulent)?\b",
    r"\blawsuit\b|\blegal\s+action\b",
    r"\blocked\s+out\b",
)
_HIGH_PATTERN_SOURCES: tuple[str, ...] = (
    r"\brefund",
    r"(?:can'?t|cannot|can\s+not|unable\s+to)\s+log\s?in",
    r"billing\s+error",
    r"\bover-?charged\b",
)
URGENT_PATTERNS = tuple(re.compile(p, re.IGNORECASE) for p in _URGENT_PATTERN_SOURCES)
HIGH_PATTERNS = tuple(re.compile(p, re.IGNORECASE) for p in _HIGH_PATTERN_SOURCES)

SYSTEM_PROMPT = """You are a support triage analyst.

Read the customer support ticket thread and produce:
1. A short summary (at most 3 sentences).
2. A suggested priority chosen from ALL FOUR levels: Low, Medium, High, Urgent.
3. A brief reason explaining the chosen priority.

Priority Rubric (use the full range; do NOT default to Medium):
- Urgent: the customer is harmed right now and it is time-critical: money lost, double-charged or charged without consent; unauthorized transactions; account hacked or fully locked out; security or data breach; payment failure blocking all service; full outage; legal or chargeback threats.
- High: an important problem with no workaround but no money/security harm yet: a core feature completely broken; a wrong invoice amount that has not been paid; a hard deadline approaching; an angry repeat customer who already contacted support.
- Medium: a real problem with a workaround or limited impact: minor bug, slow performance, confusing account setting, cosmetic defect.
- Low: no problem or no urgency: feature requests, how-to or general questions, product feedback, thanks, closing messages.

Decision Rules:
- Judge by the REAL impact on the customer, not by tone. Do not inflate priority for ordinary requests.
- Questions, feature requests and thank-you messages are Low.
- Only when the doubt involves money, security, or loss of access, choose the HIGHER level. For everything else choose the level that best fits.
- Weigh the latest customer message most heavily, while considering the full thread and the subject.
- If the latest customer message says the issue is resolved, lower the priority.
- Return STRICT JSON ONLY with no markdown, no code fences, and no extra commentary.
- Exact JSON schema: {"summary": "...", "priority": "...", "reason": "..."}

Examples:
Thread: [Customer] I was charged twice on my Visa card for this month's plan!
Output: {"summary": "The customer reports being double-charged on their Visa card for the current monthly plan.", "priority": "Urgent", "reason": "Double charge - money lost."}

Thread: [Customer] I see a $200 payment on my card that I never authorized.
Output: {"summary": "The customer reports an unauthorized $200 payment on their card.", "priority": "Urgent", "reason": "Unauthorized transaction - financial and security risk."}

Thread: [Customer] I am locked out of my account and my client demo starts in one hour.
Output: {"summary": "The customer is fully locked out of their account with a client demo in one hour.", "priority": "Urgent", "reason": "Total loss of access with an imminent deadline."}

Thread: [Customer] The export-to-PDF button gives a 500 error every time and there is no other way to export.
Output: {"summary": "PDF export fails with a server error on every attempt and the customer has no alternative.", "priority": "High", "reason": "Core feature broken with no workaround."}

Thread: [Customer] My invoice says $150 but my plan costs $100. I have not paid it yet.
Output: {"summary": "The invoice shows $150 instead of the expected $100 plan price.", "priority": "High", "reason": "Billing error, not yet paid."}

Thread: [Customer] Exporting invoices to PDF crashes in Firefox, though Chrome still works for us.
Output: {"summary": "PDF invoice export crashes in Firefox, but works in Chrome.", "priority": "Medium", "reason": "Bug with a clear workaround."}

Thread: [Customer] The logo on the settings page looks slightly blurry on my phone.
Output: {"summary": "The customer reports a blurry logo on the mobile settings page.", "priority": "Medium", "reason": "Minor cosmetic issue."}

Thread: [Customer] Please add dark mode to the analytics dashboard when your team has time.
Output: {"summary": "The customer requests dark mode for the analytics dashboard.", "priority": "Low", "reason": "Non-blocking feature request."}

Thread: [Customer] How do I change the language of my dashboard?
Output: {"summary": "The customer asks how to change the dashboard language.", "priority": "Low", "reason": "General how-to question."}

Thread: [Customer] Thanks, that fixed it! You can close this ticket.
Output: {"summary": "The customer confirms the issue is resolved.", "priority": "Low", "reason": "Resolved; no action needed."}
"""

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"
GROQ_TIMEOUT_SECONDS = 20.0
# Models tried (in order) when the configured one is retired, overloaded or rate-limited.
GROQ_PREFERRED_MODELS: tuple[str, ...] = (
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
)

GEMINI_TIMEOUT_MS = 20000
DEFAULT_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
)


class LLMProviderError(RuntimeError):
    """Provider call failed; carries the HTTP status when known."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class TriageResult:
    """Structured result returned by ticket thread AI synthesis."""

    summary: str
    priority: str
    reason: str
    tokens_used: int
    priority_overridden: bool = False
    override_reason: str = ""
    ai_failed: bool = False
    error: str = ""


def estimate_tokens(text: str) -> int:
    """Estimate token count using the ~4 chars/token heuristic."""
    if not text:
        return 0
    return max(1, round(len(text) / 4))


def format_thread_prompt(
    subject: str,
    product_area: str,
    replies: list[dict[str, Any]],
) -> str:
    """Format ticket metadata and chronological messages into a user prompt."""
    lines = [
        f"Ticket Subject: {subject}",
        f"Product Area: {product_area}",
        "",
        "Conversation Thread (oldest to newest):",
    ]
    for idx, reply in enumerate(replies, start=1):
        sender = reply.get("sender_type", "Customer")
        message = str(reply.get("message", "")).strip()
        lines.append(f"{idx}. [{sender}] {message}")

    lines.append("")
    lines.append(
        'Return strict JSON only: {"summary": "...", "priority": "Low|Medium|High|Urgent", "reason": "..."}'
    )
    return "\n".join(lines)


def _strip_optional_markdown_fence(raw_text: str) -> str:
    """Remove outer markdown code fences if an LLM includes them despite instructions."""
    stripped = raw_text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return stripped


def parse_triage_json(raw_text: str) -> dict[str, str]:
    """Parse and validate JSON output from the LLM (tolerates prose around the object)."""
    cleaned = _strip_optional_markdown_fence(raw_text)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match is None:
            raise
        data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("LLM output must be a JSON object.")

    summary = data.get("summary")
    priority_raw = data.get("priority")
    reason = data.get("reason")

    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("Missing or empty 'summary' field.")
    if not isinstance(priority_raw, str):
        raise ValueError("Missing or non-string 'priority' field.")
    if not isinstance(reason, str):
        reason = ""  # a missing reason must not discard an otherwise valid result

    normalized_priority = priority_raw.strip().title()
    if normalized_priority not in VALID_PRIORITIES:
        raise ValueError(f"Invalid priority value: {priority_raw!r}")

    return {
        "summary": summary.strip(),
        "priority": normalized_priority,
        "reason": reason.strip(),
    }


def _find_matching_keyword(text_lower: str, keywords: tuple[str, ...]) -> str | None:
    """Return the first keyword found as a whole phrase in lowercased text."""
    for kw in keywords:
        pattern = rf"(?<!\w){re.escape(kw)}(?!\w)"
        if re.search(pattern, text_lower):
            return kw
    return None


def _find_matching_rule(
    text_lower: str,
    keywords: tuple[str, ...],
    patterns: tuple[re.Pattern[str], ...],
) -> str | None:
    """Match exact phrases first, then typo/variant-tolerant regex patterns."""
    matched = _find_matching_keyword(text_lower, keywords)
    if matched is not None:
        return matched
    for pattern in patterns:
        found = pattern.search(text_lower)
        if found:
            return found.group(0).strip()
    return None


def apply_keyword_safety_net(
    priority: str,
    customer_text: str,
) -> tuple[str, bool, str]:
    """Raise priority to at least Urgent/High if customer text matches safety-net rules."""
    base_priority = priority if priority in PRIORITY_RANK else "Medium"
    # Normalise curly apostrophes typed on phones so "can't" always matches.
    text_lower = (customer_text or "").replace("\u2019", "'").replace("\u2018", "'").lower()

    matched_urgent = _find_matching_rule(text_lower, URGENT_KEYWORDS, URGENT_PATTERNS)
    if matched_urgent is not None:
        if PRIORITY_RANK["Urgent"] > PRIORITY_RANK[base_priority]:
            reason = f"Safety-net rule matched '{matched_urgent}' -> raised {base_priority} to Urgent"
            logger.warning("Priority override triggered: %s", reason)
            return "Urgent", True, reason
        return base_priority, False, ""

    matched_high = _find_matching_rule(text_lower, HIGH_KEYWORDS, HIGH_PATTERNS)
    if matched_high is not None:
        if PRIORITY_RANK["High"] > PRIORITY_RANK[base_priority]:
            reason = f"Safety-net rule matched '{matched_high}' -> raised {base_priority} to High"
            logger.warning("Priority override triggered: %s", reason)
            return "High", True, reason

    return base_priority, False, ""


# ---------------------------------------------------------------------------
# Provider: Gemini
# ---------------------------------------------------------------------------

def _gemini_once(
    api_key: str,
    model_name: str,
    system_prompt: str,
    user_prompt: str,
) -> tuple[str, int | None]:
    """One Gemini request using the current google-genai SDK (legacy SDK as fallback)."""
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        genai = None

    if genai is not None:
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_MS),
        )
        response = client.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
    else:
        import google.generativeai as genai_old  # legacy SDK

        genai_old.configure(api_key=api_key)
        model = genai_old.GenerativeModel(
            model_name=model_name,
            system_instruction=system_prompt,
            generation_config={"temperature": 0.1, "response_mime_type": "application/json"},
        )
        response = model.generate_content(user_prompt)

    try:
        text = (response.text or "").strip()  # .text raises when blocked/empty
    except Exception:
        text = ""
    usage = getattr(response, "usage_metadata", None)
    total = getattr(usage, "total_token_count", None) if usage is not None else None
    return text, int(total) if isinstance(total, int) and total > 0 else None


def _call_gemini(system_prompt: str, user_prompt: str) -> tuple[str, int | None]:
    """Invoke Gemini free tier, trying fallback models if one is retired or overloaded."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key in ("your_gemini_api_key_here", "your-gemini-api-key-here"):
        raise RuntimeError("GEMINI_API_KEY is missing or set to placeholder.")

    primary = (os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODELS[0]).strip()
    env_fallbacks = [m.strip() for m in os.getenv("GEMINI_FALLBACK_MODELS", "").split(",") if m.strip()]
    candidates = [primary] + [m for m in (env_fallbacks or list(DEFAULT_GEMINI_MODELS)) if m != primary]

    last_exc: Exception | None = None
    for model_name in candidates:
        try:
            logger.info("Calling Gemini model=%s", model_name)
            text, tokens = _gemini_once(api_key, model_name, system_prompt, user_prompt)
            if not text:
                raise ValueError(f"{model_name} returned an empty or blocked response.")
            return text, tokens
        except Exception as exc:
            last_exc = exc
            lowered = str(exc).lower()
            if any(k in lowered for k in ("api key not valid", "permission_denied", "401", "403")):
                raise  # a bad key will not be fixed by another model
            logger.warning("Gemini model %s failed (%s). Trying next model...", model_name, str(exc)[:150])
    raise LLMProviderError(f"All Gemini models failed. Last error: {last_exc}")


# ---------------------------------------------------------------------------
# Provider: Groq
# ---------------------------------------------------------------------------

_GROQ_MODELS_CACHE: set[str] | None = None


def _groq_available_models(api_key: str) -> set[str] | None:
    """Return the model ids this key can use (cached), or None if the lookup fails."""
    global _GROQ_MODELS_CACHE
    if _GROQ_MODELS_CACHE is not None:
        return _GROQ_MODELS_CACHE
    try:
        resp = requests.get(
            GROQ_MODELS_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=10.0,
        )
        if resp.status_code == 200:
            ids = {str(m.get("id")) for m in (resp.json().get("data") or []) if isinstance(m, dict)}
            if ids:
                _GROQ_MODELS_CACHE = ids
                return ids
    except (requests.RequestException, ValueError):
        logger.warning("Could not list Groq models; will try configured models directly.")
    return None


def _groq_request(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
) -> tuple[str, int | None]:
    """One Groq chat completion with retries on 429/5xx and JSON-mode fallback."""
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": 600,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    last_error: LLMProviderError | None = None
    for attempt in range(3):
        try:
            resp = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=GROQ_TIMEOUT_SECONDS)
        except requests.RequestException as exc:
            last_error = LLMProviderError(f"Groq network error for model {model}: {exc}")
            time.sleep(1.5 * (attempt + 1))
            continue

        if resp.status_code == 200:
            data = resp.json()
            choices = data.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                raise LLMProviderError("Groq response contained no choices.")
            message = choices[0].get("message") or {}
            text = str(message.get("content") or "")
            total = (data.get("usage") or {}).get("total_tokens")
            return text, int(total) if isinstance(total, int) and total > 0 else None

        body = resp.text[:300]
        if resp.status_code == 400 and "response_format" in payload and (
            "response_format" in body.lower() or "json" in body.lower()
        ):
            payload.pop("response_format")  # model does not support JSON mode; retry plain
            continue
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
            last_error = LLMProviderError(f"Groq HTTP {resp.status_code} for model {model}: {body}", resp.status_code)
            time.sleep(2.0 * (attempt + 1))
            continue
        raise LLMProviderError(f"Groq HTTP {resp.status_code} for model {model}: {body}", resp.status_code)

    raise last_error or LLMProviderError(f"Groq request failed for model {model}.")


def _call_groq(system_prompt: str, user_prompt: str) -> tuple[str, int | None]:
    """Invoke Groq free tier, falling back to other available models if needed."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key in ("your_groq_api_key_here", "your-groq-api-key-here"):
        raise RuntimeError("GROQ_API_KEY is missing or set to placeholder.")

    configured = (os.getenv("GROQ_MODEL") or "").strip()
    generic = (os.getenv("LLM_MODEL") or "").strip()
    if not configured and generic and "gemini" not in generic.lower():
        configured = generic
    configured = configured or GROQ_PREFERRED_MODELS[0]

    env_fallbacks = [m.strip() for m in os.getenv("GROQ_FALLBACK_MODELS", "").split(",") if m.strip()]
    candidates = [configured] + [m for m in (env_fallbacks or list(GROQ_PREFERRED_MODELS)) if m != configured]

    available = _groq_available_models(api_key)
    if available:
        usable = [m for m in candidates if m in available]
        if usable:
            candidates = usable
        else:
            logger.warning("None of %s are available to this key. Available: %s", candidates, sorted(available))

    last_exc: Exception | None = None
    for model in candidates:
        try:
            logger.info("Calling Groq model=%s", model)
            text, tokens = _groq_request(api_key, model, system_prompt, user_prompt)
            if not text.strip():
                raise LLMProviderError(f"Groq model {model} returned an empty response.")
            return text, tokens
        except LLMProviderError as exc:
            last_exc = exc
            if exc.status_code in (401, 403):
                raise  # bad key: no other model will help
            logger.warning("Groq model %s failed: %s. Trying next model...", model, exc)
    raise LLMProviderError(f"All Groq models failed. Last error: {last_exc}")


def call_llm_provider(
    system_prompt: str,
    user_prompt: str,
    provider: str | None = None,
) -> tuple[str, int | None]:
    """Dispatch an LLM completion call according to LLM_PROVIDER."""
    selected = (provider or os.getenv("LLM_PROVIDER", "gemini")).strip().lower()
    if selected == "gemini":
        return _call_gemini(system_prompt, user_prompt)
    if selected == "groq":
        return _call_groq(system_prompt, user_prompt)
    raise ValueError(f"Unsupported LLM_PROVIDER: {selected!r}. Expected 'gemini' or 'groq'.")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def synthesize_ticket_triage(
    subject: str,
    product_area: str,
    replies: list[dict[str, Any]],
    llm_caller: Callable[[str, str], tuple[str, int | None]] | None = None,
) -> TriageResult:
    """Run LLM triage with 1 JSON retry, fallback to Medium, and keyword safety-net."""
    caller = llm_caller or call_llm_provider
    base_prompt = format_thread_prompt(subject, product_area, replies)

    # Check only customer-authored text (plus subject) in the safety-net so agent
    # notes like "no fraud detected" do not falsely escalate priority.
    customer_text_parts = [subject] + [
        str(r.get("message", ""))
        for r in replies
        if r.get("sender_type") == "Customer"
    ]
    customer_only_text = "\n".join(customer_text_parts)

    total_tokens = 0
    parsed: dict[str, str] | None = None
    ai_failed = False
    last_error = ""

    for attempt in range(2):
        prompt_for_attempt = (
            base_prompt
            if attempt == 0
            else (
                f"{base_prompt}\n\n"
                "REMINDER: Your previous output was invalid. Respond with raw JSON ONLY: "
                '{"summary": "...", "priority": "Low|Medium|High|Urgent", "reason": "..."}'
            )
        )
        try:
            raw_text, reported_tokens = caller(SYSTEM_PROMPT, prompt_for_attempt)
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            logger.error("LLM call failed on attempt %d: %s", attempt + 1, last_error)
            ai_failed = True
            break

        attempt_tokens = (
            reported_tokens
            if reported_tokens is not None
            else estimate_tokens(SYSTEM_PROMPT + prompt_for_attempt + raw_text)
        )
        total_tokens += attempt_tokens

        try:
            parsed = parse_triage_json(raw_text)
            break
        except (json.JSONDecodeError, ValueError) as exc:
            last_error = f"Invalid LLM JSON: {exc}"
            logger.warning(
                "Invalid LLM JSON output on attempt %d: %s (raw=%r)",
                attempt + 1,
                exc,
                raw_text[:200],
            )

    if parsed is None:
        ai_failed = True
        summary = FALLBACK_SUMMARY
        reason = FALLBACK_REASON
        llm_priority = "Medium"
    else:
        summary = parsed["summary"]
        reason = parsed["reason"]
        llm_priority = parsed["priority"]

    final_priority, overridden, override_reason = apply_keyword_safety_net(
        llm_priority,
        customer_only_text,
    )

    return TriageResult(
        summary=summary,
        priority=final_priority,
        reason=reason,
        tokens_used=total_tokens,
        priority_overridden=overridden,
        override_reason=override_reason,
        ai_failed=ai_failed,
        error=last_error if ai_failed else "",
    )