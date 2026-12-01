"""Populate the local SQLite database with realistic demo tickets."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import db
import services

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _demo_llm_caller(system_prompt: str, user_prompt: str) -> tuple[str, int | None]:
    """Return deterministic, realistic triage JSON for offline/no-key demo seeding."""
    _ = system_prompt
    lower = user_prompt.lower()

    if "charged twice" in lower or "double-charged" in lower or "double charged" in lower:
        payload = {
            "summary": "Customer was billed twice for their annual Pro subscription and needs immediate reversal of the duplicate charge.",
            "priority": "Urgent",
            "reason": "Customer lost money due to a duplicate charge.",
        }
    elif "hacked" in lower or "unauthorized" in lower:
        payload = {
            "summary": "Customer reports unauthorized login activity and an unrequested password change on their account.",
            "priority": "Urgent",
            "reason": "Suspected account compromise / security incident.",
        }
    elif "sso" in lower or "board demo" in lower:
        payload = {
            "summary": "Customer's team SSO authentication is failing completely ahead of tomorrow's board demo with no workaround.",
            "priority": "High",
            "reason": "Core authentication feature broken with an approaching deadline.",
        }
    elif "tax calculation" in lower:
        # Intentionally return Medium so the deterministic 'refund' safety-net rule
        # demonstrates an automatic override to High in the UI.
        payload = {
            "summary": "Customer noticed an incorrect VAT tax calculation on their latest invoice and requests a partial refund.",
            "priority": "Medium",
            "reason": "Single invoice calculation discrepancy.",
        }
    elif "safari" in lower:
        payload = {
            "summary": "PDF report export fails on Safari, though the customer confirmed exports still work properly in Chrome.",
            "priority": "Medium",
            "reason": "Bug has a confirmed browser workaround.",
        }
    elif "billing contact" in lower:
        payload = {
            "summary": "Customer asked to update their company billing contact email; agent completed the update and confirmed.",
            "priority": "Low",
            "reason": "Routine administrative account update.",
        }
    elif "dark mode" in lower:
        payload = {
            "summary": "Customer requested a dark mode theme option for the analytics dashboard.",
            "priority": "Low",
            "reason": "Non-urgent product feature request.",
        }
    else:
        payload = {
            "summary": "Customer requested scheduled weekly CSV exports sent to their operations inbox.",
            "priority": "Low",
            "reason": "Feature enhancement inquiry.",
        }

    raw = json.dumps(payload)
    approx_tokens = max(1, round((len(user_prompt) + len(raw)) / 4))
    return raw, approx_tokens


def _demo_domain_checker(email: str) -> str:
    """Offline-safe domain check matching Disify behavior for demo seed data."""
    domain = email.rsplit("@", 1)[-1].lower()
    if domain in {"mailinator.com", "tempmail.com", "10minutemail.com"}:
        return "disposable"
    return "ok"


DEMO_TICKETS: list[dict[str, Any]] = [
    {
        "subject": "Charged twice for Pro annual plan",
        "customer_email": "maria.gonzalez@acmecorp.com",
        "product_area": "Billing",
        "initial_message": (
            "I upgraded to the Pro annual plan 20 minutes ago and my corporate card "
            "was charged twice for $499. Please reverse the second charge immediately."
        ),
        "follow_ups": [],
        "close": False,
    },
    {
        "subject": "Account hacked - unauthorized password change",
        "customer_email": "david.kim@northstar.io",
        "product_area": "Account",
        "initial_message": (
            "I just got an alert that someone changed my account password from an "
            "unfamiliar IP. I think my account was hacked and there is unauthorized access."
        ),
        "follow_ups": [
            ("Agent", "We have locked active sessions while our security team reviews the logs."),
            ("Customer", "Thank you, please confirm when my account is secured and I can sign back in."),
        ],
        "close": False,
    },
    {
        "subject": "SSO login broken ahead of board demo",
        "customer_email": "priya.patel@finledger.com",
        "product_area": "Bug",
        "initial_message": (
            "Since this morning's release, Okta SSO fails with HTTP 500 for our entire team. "
            "There is no password fallback enabled and we have a board demo tomorrow morning."
        ),
        "follow_ups": [
            ("Agent", "Thanks Priya, our auth engineers are inspecting the SAML callback logs now."),
        ],
        "close": False,
    },
    {
        "subject": "Incorrect VAT rate on March invoice",
        "customer_email": "lucas.meyer@bauhaus-digital.de",
        "product_area": "Billing",
        "initial_message": (
            "Our March invoice shows an incorrect tax calculation with double VAT applied. "
            "Please issue a corrected invoice and process a refund for the difference."
        ),
        "follow_ups": [],
        "close": False,
    },
    {
        "subject": "PDF export fails on Safari 17",
        "customer_email": "claire.dubois@atelier.fr",
        "product_area": "Bug",
        "initial_message": (
            "Clicking Export PDF on Safari opens a blank tab. Chrome works fine as a "
            "workaround for now, so it is not blocking our weekly report."
        ),
        "follow_ups": [
            ("Agent", "Thanks for flagging this! We reproduced it on Safari and logged a frontend fix."),
        ],
        "close": False,
    },
    {
        "subject": "Update primary billing contact email",
        "customer_email": "omar.hassan@desertwave.ae",
        "product_area": "Account",
        "initial_message": "Could you please update our billing email to finance@desertwave.ae?",
        "follow_ups": [
            ("Agent", "Done! Your billing contact has been updated to finance@desertwave.ae."),
        ],
        "close": True,
    },
    {
        "subject": "Add dark mode to analytics dashboard",
        "customer_email": "sofia.rossi@studioverde.it",
        "product_area": "Feature Request",
        "initial_message": (
            "Please add dark mode to the analytics dashboard! Our team works late evenings "
            "and it would be much easier on the eyes."
        ),
        "follow_ups": [],
        "close": False,
    },
    {
        "subject": "Scheduled weekly CSV exports",
        "customer_email": "qa.evaluator@mailinator.com",
        "product_area": "Feature Request",
        "initial_message": (
            "Is there a way to schedule automated weekly CSV exports of closed tickets?"
        ),
        "follow_ups": [],
        "close": False,
    },
]


def seed_database(
    db_path: str | Path | None = None,
    use_live: bool = False,
    reset: bool = False,
) -> int:
    """Create demo tickets and replies, returning how many new tickets were inserted."""
    if reset:
        target = Path(db_path) if db_path else Path(db.get_default_db_path())
        if target.exists():
            target.unlink()
            logger.info("Deleted existing database at %s", target)

    db.init_db(db_path)

    llm_caller = None if use_live else _demo_llm_caller
    domain_checker = None if use_live else _demo_domain_checker

    # Track existing (email, subject) pairs regardless of Open/Closed status so
    # re-running seed_database does not duplicate previously closed demo tickets.
    existing_keys = {
        (t["customer_email"].lower(), t["subject"].strip().lower())
        for t in db.list_tickets(db_path=db_path)
    }

    created_count = 0
    for item in DEMO_TICKETS:
        key = (item["customer_email"].lower(), item["subject"].strip().lower())
        if key in existing_keys:
            logger.info("Skipping already-seeded ticket: %s", item["subject"])
            continue
        try:
            ticket = services.create_ticket(
                subject=item["subject"],
                customer_email=item["customer_email"],
                product_area=item["product_area"],
                initial_message=item["initial_message"],
                db_path=db_path,
                llm_caller=llm_caller,
                domain_checker=domain_checker,
            )
            for sender_type, msg in item["follow_ups"]:
                services.add_reply(
                    ticket_id=ticket["id"],
                    sender_type=sender_type,
                    message=msg,
                    db_path=db_path,
                    llm_caller=llm_caller,
                )
            if item["close"]:
                services.close_ticket(ticket["id"], db_path=db_path)
            created_count += 1
        except services.DuplicateTicketError:
            logger.info("Skipping already-seeded open ticket: %s", item["subject"])

    logger.info("Seed complete: created %d demo ticket(s).", created_count)
    return created_count


def main() -> None:
    """CLI entry point for seeding demo tickets."""
    parser = argparse.ArgumentParser(description="Seed Ticket Triage Assistant demo data.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use live LLM_PROVIDER and Disify API instead of offline demo responses.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete the existing SQLite database file before seeding.",
    )
    args = parser.parse_args()
    seed_database(use_live=args.live, reset=args.reset)


if __name__ == "__main__":
    main()
