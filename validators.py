"""Input validation and external domain enrichment helpers."""

from __future__ import annotations

import logging
from urllib.parse import quote

import requests
from email_validator import EmailNotValidError, validate_email

logger = logging.getLogger(__name__)

DISIFY_URL_TEMPLATE = "https://www.disify.com/api/email/{email}"
DISIFY_TIMEOUT_SECONDS = 5.0


class EmailValidationError(ValueError):
    """Raised when a customer email address fails syntax validation."""


def validate_email_address(email: str) -> str:
    """Validate email syntax via email-validator and return the normalized address."""
    cleaned = (email or "").strip()
    if not cleaned:
        raise EmailValidationError("Customer email is required.")

    try:
        # check_deliverability=False avoids blocking on DNS MX lookups in offline/test runs.
        result = validate_email(cleaned, check_deliverability=False)
        return result.normalized
    except EmailNotValidError as exc:
        raise EmailValidationError(f"Please enter a valid email address ({exc}).") from exc


def check_disposable_domain(
    email: str,
    timeout: float = DISIFY_TIMEOUT_SECONDS,
) -> str:
    """Query Disify to flag disposable email domains, falling back to 'unknown'."""
    encoded_email = quote(email.strip(), safe="")
    url = DISIFY_URL_TEMPLATE.format(email=encoded_email)

    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        logger.warning("Disify lookup failed for %s: %s", email, exc)
        return "unknown"

    if not isinstance(payload, dict) or not isinstance(payload.get("disposable"), bool):
        logger.warning("Disify returned unexpected payload for %s: %r", email, payload)
        return "unknown"

    return "disposable" if payload["disposable"] else "ok"
