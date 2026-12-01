"""Unit and integration tests for Ticket Triage Assistant (network & LLM mocked)."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

# Ensure project root is importable when running `pytest` directly without `-m`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import db
import llm
import seed_data
import services
import validators


@pytest.fixture()
def temp_db(tmp_path: Path) -> Path:
    """Provide an isolated initialized SQLite database path per test."""
    db_file = tmp_path / "test_triage.db"
    db.init_db(db_file)
    return db_file


def test_email_validation_accepts_valid_and_rejects_invalid(temp_db: Path) -> None:
    """Valid emails normalize cleanly; bad emails raise EmailValidationError."""
    normalized = validators.validate_email_address("  Alice@Example.COM ")
    assert normalized == "Alice@example.com"

    with pytest.raises(validators.EmailValidationError):
        validators.validate_email_address("not-an-email")

    with pytest.raises(validators.EmailValidationError):
        validators.validate_email_address("")

    # Ticket creation must reject invalid emails before creating anything.
    with pytest.raises(validators.EmailValidationError):
        services.create_ticket(
            subject="Broken login",
            customer_email="bad@@email",
            product_area="Account",
            initial_message="Help me sign in",
            db_path=temp_db,
        )
    assert db.list_tickets(db_path=temp_db) == []


def test_disify_domain_enrichment_and_failure_fallback(temp_db: Path) -> None:
    """Disify maps true/false cleanly and falls back to 'unknown' on timeout/bad data."""
    ok_resp = MagicMock()
    ok_resp.raise_for_status.return_value = None
    ok_resp.json.return_value = {"disposable": False}

    disposable_resp = MagicMock()
    disposable_resp.raise_for_status.return_value = None
    disposable_resp.json.return_value = {"disposable": True}

    bad_payload_resp = MagicMock()
    bad_payload_resp.raise_for_status.return_value = None
    bad_payload_resp.json.return_value = {"unexpected": "shape"}

    with patch("validators.requests.get", return_value=ok_resp) as mock_get:
        assert validators.check_disposable_domain("alice@company.com") == "ok"
        assert mock_get.call_args.kwargs["timeout"] == 5.0

    with patch("validators.requests.get", return_value=disposable_resp):
        assert validators.check_disposable_domain("temp@mailinator.com") == "disposable"

    with patch("validators.requests.get", return_value=bad_payload_resp):
        assert validators.check_disposable_domain("alice@company.com") == "unknown"

    # Disify timeout during ticket creation must log a warning, set 'unknown', and succeed.
    mock_llm = MagicMock(
        return_value=(
            json.dumps(
                {"summary": "Dark mode request.", "priority": "Low", "reason": "Feature request"}
            ),
            42,
        )
    )
    with patch("validators.requests.get", side_effect=requests.Timeout("timed out")):
        ticket = services.create_ticket(
            subject="Add dark mode",
            customer_email="alice@company.com",
            product_area="Feature Request",
            initial_message="Please add dark mode.",
            db_path=temp_db,
            llm_caller=mock_llm,
        )

    assert ticket["domain_flag"] == "unknown"
    assert ticket["status"] == "Open"
    assert ticket["priority"] == "Low"


def test_open_ticket_uniqueness_rule(temp_db: Path) -> None:
    """No two Open tickets may share customer_email + subject; Closed tickets are allowed."""
    mock_llm = MagicMock(
        return_value=(
            json.dumps({"summary": "Bug report.", "priority": "Medium", "reason": "Has workaround"}),
            30,
        )
    )
    t1 = services.create_ticket(
        subject="Export issue",
        customer_email="bob@example.com",
        product_area="Bug",
        initial_message="Export crashes in Safari.",
        db_path=temp_db,
        llm_caller=mock_llm,
        domain_checker=lambda _: "ok",
    )

    with pytest.raises(services.DuplicateTicketError):
        services.create_ticket(
            subject="  export issue ",
            customer_email="BOB@example.com",
            product_area="Bug",
            initial_message="Trying again.",
            db_path=temp_db,
            llm_caller=mock_llm,
            domain_checker=lambda _: "ok",
        )

    services.close_ticket(t1["id"], db_path=temp_db)

    t2 = services.create_ticket(
        subject="Export issue",
        customer_email="bob@example.com",
        product_area="Bug",
        initial_message="Issue returned.",
        db_path=temp_db,
        llm_caller=mock_llm,
        domain_checker=lambda _: "ok",
    )
    assert t2["id"] != t1["id"]

    # Reopening t1 while t2 is Open must fail cleanly.
    with pytest.raises(services.DuplicateTicketError):
        services.reopen_ticket(t1["id"], db_path=temp_db)


def test_ai_runs_only_on_customer_replies_and_reopens_closed_tickets(
    temp_db: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Agent replies skip AI and keep Closed state; Customer replies run AI and reopen."""
    caplog.set_level(logging.INFO)
    mock_llm = MagicMock(
        side_effect=[
            (
                json.dumps(
                    {
                        "summary": "Customer asks about invoice format.",
                        "priority": "Low",
                        "reason": "General question",
                    }
                ),
                40,
            ),
            (
                json.dumps(
                    {
                        "summary": "Customer replies that checkout is down with payment failure.",
                        "priority": "Urgent",
                        "reason": "Payment failure blocking service",
                    }
                ),
                55,
            ),
        ]
    )

    ticket = services.create_ticket(
        subject="Invoice question",
        customer_email="carol@example.com",
        product_area="Billing",
        initial_message="Can I get a PDF copy of my invoice?",
        db_path=temp_db,
        llm_caller=mock_llm,
        domain_checker=lambda _: "ok",
    )
    assert mock_llm.call_count == 1
    assert ticket["reply_count"] == 1
    assert ticket["priority"] == "Low"

    services.close_ticket(ticket["id"], db_path=temp_db)

    # Agent reply on Closed ticket: increments count, does NOT reopen, does NOT invoke AI.
    agent_outcome = services.add_reply(
        ticket_id=ticket["id"],
        sender_type="Agent",
        message="Internal note: archived PDF copy in portal.",
        db_path=temp_db,
        llm_caller=mock_llm,
    )
    assert mock_llm.call_count == 1
    assert agent_outcome["ai_ran"] is False
    assert agent_outcome["reopened"] is False
    assert agent_outcome["ticket"]["status"] == "Closed"
    assert agent_outcome["ticket"]["reply_count"] == 2
    assert agent_outcome["ticket"]["priority"] == "Low"
    assert agent_outcome["ticket"]["synthesis_cost"] == 40

    # Customer reply on Closed ticket: reopens to Open, sends full thread to AI, updates triage.
    customer_outcome = services.add_reply(
        ticket_id=ticket["id"],
        sender_type="Customer",
        message="Wait, now our payment failed and service is blocked!",
        db_path=temp_db,
        llm_caller=mock_llm,
    )
    assert mock_llm.call_count == 2
    assert customer_outcome["ai_ran"] is True
    assert customer_outcome["reopened"] is True
    assert customer_outcome["ticket"]["status"] == "Open"
    assert customer_outcome["ticket"]["reply_count"] == 3
    assert customer_outcome["ticket"]["priority"] == "Urgent"
    assert customer_outcome["ticket"]["synthesis_cost"] == 95

    # Verify full thread was passed to the 2nd LLM call.
    _, second_user_prompt = mock_llm.call_args_list[1][0]
    assert "Can I get a PDF copy of my invoice?" in second_user_prompt
    assert "Internal note: archived PDF copy in portal." in second_user_prompt
    assert "payment failed" in second_user_prompt

    # Verify notifications persisted + logged.
    notifications = db.list_notifications(db_path=temp_db)
    assert len(notifications) == 3
    assert "AGENT NOTIFICATION" in caplog.text


def test_llm_json_retry_and_outage_fallback(temp_db: Path) -> None:
    """Invalid JSON retries once; double invalid or provider outage falls back safely."""
    # 1) Invalid on first call, valid on retry.
    retry_llm = MagicMock(
        side_effect=[
            ("Here is my answer: not valid json", None),
            (
                json.dumps(
                    {
                        "summary": "Core report page errors out with no workaround.",
                        "priority": "High",
                        "reason": "Core feature broken",
                    }
                ),
                None,
            ),
        ]
    )
    t1 = services.create_ticket(
        subject="Report page 500",
        customer_email="dan@example.com",
        product_area="Bug",
        initial_message="Reports fail with 500 error and we have no workaround.",
        db_path=temp_db,
        llm_caller=retry_llm,
        domain_checker=lambda _: "ok",
    )
    assert retry_llm.call_count == 2
    assert t1["priority"] == "High"
    assert t1["synthesis_cost"] > 0

    # 2) Double invalid JSON falls back to Medium without crashing.
    always_bad_llm = MagicMock(return_value=("broken output", None))
    t2 = services.create_ticket(
        subject="Settings typo",
        customer_email="eve@example.com",
        product_area="Account",
        initial_message="There is a small typo on the settings tab.",
        db_path=temp_db,
        llm_caller=always_bad_llm,
        domain_checker=lambda _: "ok",
    )
    assert always_bad_llm.call_count == 2
    assert t2["priority"] == "Medium"
    assert "failed" in t2["ai_summary"].lower()

    # 3) Provider exception during reply never breaks reply creation.
    outage_llm = MagicMock(side_effect=RuntimeError("503 Service Unavailable"))
    outcome = services.add_reply(
        ticket_id=t2["id"],
        sender_type="Customer",
        message="Also I cannot find my team tab.",
        db_path=temp_db,
        llm_caller=outage_llm,
    )
    assert outcome["ticket"]["reply_count"] == 2
    assert outcome["ticket"]["priority"] == "Medium"


def test_keyword_safety_net_overrides_low_priority(temp_db: Path) -> None:
    """Deterministic safety-net bumps Low/Medium to Urgent or High and marks override."""
    under_triage_llm = MagicMock(
        return_value=(
            json.dumps(
                {
                    "summary": "Customer mentions billing issue.",
                    "priority": "Low",
                    "reason": "Under-classified by mock",
                }
            ),
            25,
        )
    )
    urgent_ticket = services.create_ticket(
        subject="Card problem",
        customer_email="frank@example.com",
        product_area="Billing",
        initial_message="I was charged twice for my subscription today!",
        db_path=temp_db,
        llm_caller=under_triage_llm,
        domain_checker=lambda _: "ok",
    )
    assert urgent_ticket["priority"] == "Urgent"
    assert urgent_ticket["priority_overridden"] == 1
    assert "charged twice" in urgent_ticket["override_reason"]

    # High keyword rule ('refund') when LLM returned Low.
    high_ticket = services.create_ticket(
        subject="Invoice credit",
        customer_email="grace@example.com",
        product_area="Billing",
        initial_message="Please process a refund for the extra seat.",
        db_path=temp_db,
        llm_caller=under_triage_llm,
        domain_checker=lambda _: "ok",
    )
    assert high_ticket["priority"] == "High"
    assert high_ticket["priority_overridden"] == 1

    # Agent notes containing safety keywords must NOT trigger customer override.
    low_llm = MagicMock(
        return_value=(
            json.dumps(
                {
                    "summary": "General feedback.",
                    "priority": "Low",
                    "reason": "Feedback",
                }
            ),
            20,
        )
    )
    safe_ticket = services.create_ticket(
        subject="UI feedback",
        customer_email="heidi@example.com",
        product_area="Feature Request",
        initial_message="Love the dashboard layout!",
        db_path=temp_db,
        llm_caller=low_llm,
        domain_checker=lambda _: "ok",
    )
    services.add_reply(
        ticket_id=safe_ticket["id"],
        sender_type="Agent",
        message="Reviewed note: no fraud or unauthorized activity on account.",
        db_path=temp_db,
        llm_caller=low_llm,
    )
    reloaded = db.get_ticket(safe_ticket["id"], db_path=temp_db)
    assert reloaded is not None
    assert reloaded["priority"] == "Low"
    assert reloaded["priority_overridden"] == 0


def test_seed_data_and_metrics(temp_db: Path) -> None:
    """seed_database creates 8 demo tickets idempotently and populates metrics."""
    created = seed_data.seed_database(db_path=temp_db, use_live=False)
    assert created == 8

    created_again = seed_data.seed_database(db_path=temp_db, use_live=False)
    assert created_again == 0

    metrics = db.get_metrics(db_path=temp_db)
    assert metrics["total_tickets"] == 8
    assert metrics["total_tokens"] > 0
    assert metrics["total_replies"] >= 8
    assert metrics["replies_by_sender"]["Customer"] >= 8
    assert metrics["replies_by_sender"]["Agent"] >= 1
    assert metrics["by_priority"]["Urgent"] >= 1
    assert metrics["by_priority"]["Low"] >= 1

    recent_replies = db.list_recent_replies(db_path=temp_db)
    assert len(recent_replies) == metrics["total_replies"]
    # Newest reply must appear first.
    assert recent_replies[0]["reply_id"] > recent_replies[-1]["reply_id"]

    agent_only = db.list_recent_replies(sender_type="Agent", db_path=temp_db)
    assert agent_only
    assert all(r["sender_type"] == "Agent" for r in agent_only)

    previews = db.get_ticket_reply_previews(db_path=temp_db)
    assert len(previews) == 8


def test_groq_provider_dispatch_with_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    """LLM_PROVIDER=groq sends Chat Completions HTTP call and extracts usage tokens."""
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setattr(llm, "_GROQ_MODELS_CACHE", None)

    models_resp = MagicMock()
    models_resp.status_code = 200
    models_resp.json.return_value = {"data": [{"id": "llama-3.1-8b-instant"}]}

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "summary": "Customer asks for dark mode.",
                            "priority": "Low",
                            "reason": "Feature request",
                        }
                    )
                }
            }
        ],
        "usage": {"total_tokens": 118},
    }

    with (
        patch("llm.requests.get", return_value=models_resp),
        patch("llm.requests.post", return_value=mock_resp) as mock_post,
    ):
        result = llm.synthesize_ticket_triage(
            subject="Dark mode",
            product_area="Feature Request",
            replies=[{"sender_type": "Customer", "message": "Please add dark mode."}],
        )

    assert mock_post.called
    assert result.priority == "Low"
    assert result.tokens_used == 118
    assert result.ai_failed is False


def test_ist_timestamp_formatting() -> None:
    """UTC ISO-8601 timestamps convert cleanly to IST (+05:30) with date and time."""
    import app

    formatted = app._format_timestamp("2026-11-29T19:25:31Z")
    assert "30 Nov 2026, 12:55:31 AM IST" in formatted
    assert "IST" in app._format_ist_now()

