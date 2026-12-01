"""
diagnose.py - find out exactly why the AI summary fails.

Run with the Streamlit app STOPPED:   python diagnose.py
Uses a temporary database, so your real tickets are not touched.
"""
import logging
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
sys.path.insert(0, str(HERE))
logging.basicConfig(level=logging.INFO, format="   [%(levelname)s] %(message)s")

print("=" * 60)
print("1) Which file versions are loaded?")
print("=" * 60)
import db, llm, services  # noqa: E402

checks = {
    "llm.py      (needs FALLBACK_SUMMARY)": hasattr(llm, "FALLBACK_SUMMARY"),
    "llm.py      (needs _groq_request)": hasattr(llm, "_groq_request"),
    "services.py (needs _emergency_triage)": hasattr(services, "_emergency_triage"),
    "db.py       (needs BUSY_TIMEOUT_SECONDS)": hasattr(db, "BUSY_TIMEOUT_SECONDS"),
}
for name, ok in checks.items():
    print(f"   {'OK     ' if ok else 'OLD!!  '} {name}")
if not all(checks.values()):
    print("\n   >>> Replace every file marked OLD with the latest version, then run again.")

print("\n" + "=" * 60)
print("2) Settings from .env")
print("=" * 60)
provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
key_name = "GROQ_API_KEY" if provider == "groq" else "GEMINI_API_KEY"
key = os.getenv(key_name, "")
model = os.getenv("GROQ_MODEL" if provider == "groq" else "GEMINI_MODEL") or "(default)"
print("   LLM_PROVIDER  :", provider)
print("   model         :", model)
print(f"   {key_name:14}:", "present" if key.strip() else "MISSING", "| length:", len(key.strip()))

print("\n" + "=" * 60)
print("3) Direct AI call (shows the REAL error if it fails)")
print("=" * 60)
triage = llm.synthesize_ticket_triage(
    subject="Charged twice for subscription",
    product_area="Billing",
    replies=[{
        "sender_type": "Customer",
        "message": "I was charged twice for my monthly subscription. Please refund the extra amount today.",
    }],
)
print("   summary       :", triage.summary)
print("   priority      :", triage.priority)
print("   tokens_used   :", triage.tokens_used)
print("   ai_failed     :", triage.ai_failed)
print("   error         :", triage.error or "(none)")
print("   safety-net    :", triage.override_reason or "(not needed)")

print("\n" + "=" * 60)
print("4) Full flow through services.py (temporary database)")
print("=" * 60)
tmp_db = os.path.join(tempfile.mkdtemp(), "diag.db")
db.init_db(tmp_db)
ticket = services.create_ticket(
    subject="Charged twice for subscription",
    customer_email="rahul.sharma@gmail.com",
    product_area="Billing",
    initial_message="I was charged twice for my monthly subscription. Please refund the extra amount today.",
    db_path=tmp_db,
    domain_checker=lambda email: "ok",
)
print("   priority      :", ticket["priority"])
print("   ai_summary    :", ticket["ai_summary"])
print("   tokens        :", ticket["synthesis_cost"])
print("   overridden    :", bool(ticket["priority_overridden"]), "|", ticket["override_reason"])

print("\nDONE. Copy EVERYTHING above and send it to me.")