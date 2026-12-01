"""Business logic for creating tickets, adding replies, and triggering triage."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any, Callable

import db
import llm
import validators

logger = logging.getLogger(__name__)

DEFAULT_ASSIGNED_AGENT = "oncall-triage@company.local"


class TicketServiceError(Exception):
    """Base error for ticket service operations."""


class DuplicateTicketError(TicketServiceError):
    """Raised when attempting to create or reopen a duplicate Open ticket."""


class TicketNotFoundError(TicketServiceError):
    """Raised when a target ticket ID does not exist."""


def create_ticket(
    subject: str,
    customer_email: str,
    product_area: str,
    initial_message: str,
    db_path: str | Path | None = None,
    llm_caller: Callable[[str, str], tuple[str, int | None]] | None = None,
    domain_checker: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Validate inputs, enrich domain flag, create the ticket, and add its first reply."""
    cleaned_subject = (subject or "").strip()
    cleaned_message = (initial_message or "").strip()
    if not cleaned_subject:
        raise ValueError("Ticket subject is required.")
    if not cleaned_message:
        raise ValueError("Initial customer message is required.")
    if product_area not in db.VALID_PRODUCT_AREAS:
        raise ValueError(f"Invalid product area: {product_area!r}")

    normalized_email = validators.validate_email_address(customer_email)

    if db.has_open_ticket(normalized_email, cleaned_subject, db_path=db_path):
        raise DuplicateTicketError(
            "An Open ticket already exists for this customer email and subject."
        )

    checker = domain_checker or validators.check_disposable_domain
    domain_flag = checker(normalized_email)
    if domain_flag not in db.VALID_DOMAIN_FLAGS:
        domain_flag = "unknown"

    now_iso = db.utc_now_iso()
    try:
        ticket_id = db.insert_ticket(
            subject=cleaned_subject,
            customer_email=normalized_email,
            product_area=product_area,
            domain_flag=domain_flag,
            now_iso=now_iso,
            db_path=db_path,
        )
    except sqlite3.IntegrityError as exc:
        raise DuplicateTicketError(
            "An Open ticket already exists for this customer email and subject."
        ) from exc

    add_reply(
        ticket_id=ticket_id,
        sender_type="Customer",
        message=cleaned_message,
        db_path=db_path,
        llm_caller=llm_caller,
    )

    created = db.get_ticket(ticket_id, db_path=db_path)
    if created is None:
        raise TicketNotFoundError(f"Ticket {ticket_id} could not be loaded after creation.")
    return created


def _emergency_triage(subject: str, thread: list[dict[str, Any]]) -> llm.TriageResult:
    """Keyword-only triage used when the whole AI step crashes unexpectedly."""
    customer_text = "\n".join(
        [subject] + [str(r.get("message", "")) for r in thread if r.get("sender_type") == "Customer"]
    )
    priority, overridden, override_reason = llm.apply_keyword_safety_net("Medium", customer_text)
    return llm.TriageResult(
        summary=llm.FALLBACK_SUMMARY,
        priority=priority,
        reason="AI step crashed; keyword safety-net applied.",
        tokens_used=0,
        priority_overridden=overridden,
        override_reason=override_reason,
        ai_failed=True,
        error="AI step crashed unexpectedly",
    )


def _run_triage(
    ticket: dict[str, Any],
    ticket_id: int,
    llm_caller: Callable[[str, str], tuple[str, int | None]] | None,
    db_path: str | Path | None,
) -> bool:
    """Run AI triage for the ticket and persist it. Returns True if the AI failed."""
    thread = db.get_replies_for_ticket(ticket_id, db_path=db_path)
    try:
        triage = llm.synthesize_ticket_triage(
            subject=ticket["subject"],
            product_area=ticket["product_area"],
            replies=thread,
            llm_caller=llm_caller,
        )
    except Exception:
        logger.exception("Unexpected error during AI triage for ticket #%d", ticket_id)
        triage = _emergency_triage(ticket["subject"], thread)

    summary, reason, priority = triage.summary, triage.reason, triage.priority
    overridden, override_reason = triage.priority_overridden, triage.override_reason

    if triage.ai_failed:
        # Never erase an earlier good AI result, and never lower an existing priority,
        # just because the AI is unavailable for THIS reply.
        current = db.get_ticket(ticket_id, db_path=db_path) or {}
        previous_summary = current.get("ai_summary") or ""
        if previous_summary and previous_summary != llm.FALLBACK_SUMMARY:
            summary = previous_summary
            reason = current.get("ai_reason") or reason
            previous_priority = current.get("priority") or "Medium"
            if llm.PRIORITY_RANK.get(previous_priority, 2) > llm.PRIORITY_RANK.get(priority, 2):
                priority = previous_priority
                overridden = bool(current.get("priority_overridden"))
                override_reason = current.get("override_reason") or ""
        logger.warning(
            "AI triage unavailable for ticket #%d (%s); using fallback/safety-net result.",
            ticket_id,
            triage.error or "unknown error",
        )

    try:
        db.update_ticket_ai_triage(
            ticket_id=ticket_id,
            ai_summary=summary,
            ai_reason=reason,
            priority=priority,
            tokens_delta=triage.tokens_used,
            priority_overridden=overridden,
            override_reason=override_reason,
            db_path=db_path,
        )
    except Exception:
        # Saving the AI result must never break reply creation.
        logger.exception("Could not save AI triage result for ticket #%d", ticket_id)
    return triage.ai_failed


def add_reply(
    ticket_id: int,
    sender_type: str,
    message: str,
    db_path: str | Path | None = None,
    llm_caller: Callable[[str, str], tuple[str, int | None]] | None = None,
) -> dict[str, Any]:
    """Add a Customer or Agent reply, conditionally run AI triage, and emit an alert."""
    if sender_type not in db.VALID_SENDER_TYPES:
        raise ValueError(f"Invalid sender_type: {sender_type!r}")
    cleaned_message = (message or "").strip()
    if not cleaned_message:
        raise ValueError("Reply message cannot be empty.")

    ticket = db.get_ticket(ticket_id, db_path=db_path)
    if ticket is None:
        raise TicketNotFoundError(f"Ticket #{ticket_id} was not found.")

    # a) Deterministic updates (no AI)
    reopened = False
    new_status: str | None = None
    if ticket["status"] == "Closed" and sender_type == "Customer":
        if db.has_open_ticket(
            ticket["customer_email"],
            ticket["subject"],
            exclude_ticket_id=ticket_id,
            db_path=db_path,
        ):
            raise DuplicateTicketError(
                "Cannot reopen ticket because another Open ticket already exists with the same email and subject."
            )
        new_status = "Open"
        reopened = True

    now_iso = db.utc_now_iso()
    reply_id = db.insert_reply(
        ticket_id=ticket_id,
        sender_type=sender_type,
        message=cleaned_message,
        created_at=now_iso,
        db_path=db_path,
    )
    try:
        db.update_ticket_on_reply(
            ticket_id=ticket_id,
            last_activity=now_iso,
            new_status=new_status,
            db_path=db_path,
        )
    except sqlite3.IntegrityError as exc:
        raise DuplicateTicketError(
            "Cannot reopen ticket because another Open ticket already exists with the same email and subject."
        ) from exc

    # b) AI synthesis (ONLY when sender_type == "Customer")
    # Why we do not re-run AI synthesis on Agent replies:
    # it wastes tokens and money, adds latency, and agent notes can make the
    # priority flip-flop without any new customer information.
    # No database connection is held open while the (slow) LLM call runs.
    ai_ran = False
    ai_failed = False
    if sender_type == "Customer":
        ai_ran = True
        ai_failed = _run_triage(ticket, ticket_id, llm_caller, db_path)

    # c) Notify the simulated assigned agent and persist alert for the UI panel.
    updated_ticket = db.get_ticket(ticket_id, db_path=db_path)
    assert updated_ticket is not None
    snippet = " ".join(cleaned_message.split())[:100]
    logger.info(
        "AGENT NOTIFICATION -> agent=%s | ticket_id=%d | subject=%r | priority=%s | snippet=%r",
        DEFAULT_ASSIGNED_AGENT,
        ticket_id,
        updated_ticket["subject"],
        updated_ticket["priority"],
        snippet,
    )
    notification_id = db.insert_notification(
        ticket_id=ticket_id,
        ticket_subject=updated_ticket["subject"],
        reply_snippet=snippet,
        priority=updated_ticket["priority"],
        assigned_agent=DEFAULT_ASSIGNED_AGENT,
        created_at=now_iso,
        db_path=db_path,
    )

    return {
        "ticket": updated_ticket,
        "reply_id": reply_id,
        "reopened": reopened,
        "ai_ran": ai_ran,
        "ai_failed": ai_failed,
        "notification_id": notification_id,
    }


def close_ticket(
    ticket_id: int,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Mark an existing ticket as Closed."""
    ticket = db.get_ticket(ticket_id, db_path=db_path)
    if ticket is None:
        raise TicketNotFoundError(f"Ticket #{ticket_id} was not found.")

    db.update_ticket_status(
        ticket_id=ticket_id,
        status="Closed",
        last_activity=db.utc_now_iso(),
        db_path=db_path,
    )
    updated = db.get_ticket(ticket_id, db_path=db_path)
    assert updated is not None
    return updated


def reopen_ticket(
    ticket_id: int,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Reopen a Closed ticket while respecting the open-ticket uniqueness rule."""
    ticket = db.get_ticket(ticket_id, db_path=db_path)
    if ticket is None:
        raise TicketNotFoundError(f"Ticket #{ticket_id} was not found.")

    if db.has_open_ticket(
        ticket["customer_email"],
        ticket["subject"],
        exclude_ticket_id=ticket_id,
        db_path=db_path,
    ):
        raise DuplicateTicketError(
            "Cannot reopen ticket because another Open ticket already exists with the same email and subject."
        )

    try:
        db.update_ticket_status(
            ticket_id=ticket_id,
            status="Open",
            last_activity=db.utc_now_iso(),
            db_path=db_path,
        )
    except sqlite3.IntegrityError as exc:
        raise DuplicateTicketError(
            "Cannot reopen ticket because another Open ticket already exists with the same email and subject."
        ) from exc

    updated = db.get_ticket(ticket_id, db_path=db_path)
    assert updated is not None
    return updated