"""Build the synthetic sample dataset, the upload template and the messy validation demo.

Run from the project root:  python scripts/build_sample_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from supportiq import config  # noqa: E402
from supportiq.data.sample_generator import generate_tickets  # noqa: E402
from supportiq.data.schema import ALL_COLUMNS  # noqa: E402


def build_template() -> pd.DataFrame:
    return pd.DataFrame([
        {"ticket_id": "TKT-000001", "message": "I paid for my order three days ago but haven't "
         "received it. I contacted support twice and nobody replied.",
         "customer_id": "CUST-00001", "subject": "Order not received", "channel": "Email",
         "department": "Logistics", "created_at": "2026-11-28 10:15:00", "status": "Open",
         "resolved_at": "", "category": "Delivery and Shipping"},
        {"ticket_id": "TKT-000002", "message": "How do I change the email address on my account?",
         "customer_id": "CUST-00002", "subject": "", "channel": "Chat", "department": "",
         "created_at": "2026-11-27", "status": "Resolved", "resolved_at": "2026-11-27 16:40",
         "category": ""},
    ], columns=ALL_COLUMNS)


def build_messy_demo() -> pd.DataFrame:
    """A small file with deliberate problems, used to demonstrate and test validation.

    Headers use common alternative names to demonstrate column mapping.
    """
    long_msg = ("My order has not arrived and I need an update. " * 130).strip()  # ~6,000 chars
    rows = [
        # line 2: valid
        ["MSY-001", "CUST-1", "Late order", "My parcel is a week late, please help.", "email",
         "2026-11-20 09:00", "open", "", "Delivery"],
        # line 3: empty message -> rejected
        ["MSY-002", "CUST-2", "Help", "", "Chat", "2026-11-20", "Open", "", ""],
        # line 4: whitespace-only message -> rejected
        ["MSY-003", "CUST-3", "Help", "    ", "Chat", "2026-11-20", "Open", "", ""],
        # line 5: missing ticket id -> rejected
        ["", "CUST-4", "Refund", "Where is my refund?", "Web", "2026-11-21", "Open", "", ""],
        # lines 6-7: exact duplicate -> second rejected
        ["MSY-005", "CUST-5", "Charged twice", "I was charged twice for one order.", "Email",
         "2026-11-21 10:00", "Open", "", "Payment and Billing"],
        ["MSY-005", "CUST-5", "Charged twice", "I was charged twice for one order.", "Email",
         "2026-11-21 10:00", "Open", "", "Payment and Billing"],
        # lines 8-9: same ID, different tickets -> both rejected
        ["MSY-006", "CUST-6", "App crash", "The app crashes on launch.", "Chat",
         "2026-11-22", "Open", "", ""],
        ["MSY-006", "CUST-7", "Login", "I can't log in to my account.", "Chat",
         "2026-11-22", "Open", "", ""],
        # line 10: impossible date and a non-ISO date -> warnings, cleared
        ["MSY-007", "CUST-8", "Billing", "My invoice total looks wrong.", "Email",
         "31/02/2026", "Resolved", "yesterday", ""],
        # line 11: future date -> warning, cleared
        ["MSY-008", "CUST-9", "Delivery", "When will my order ship?", "Email",
         "2030-01-01", "Open", "", ""],
        # line 12: resolved before created -> warning, resolved_at cleared
        ["MSY-009", "CUST-10", "Refund", "Refund still pending after two weeks.", "Phone",
         "2026-11-15 12:00", "Closed", "2026-11-10 12:00", ""],
        # line 13: unknown status and unknown category -> warnings
        ["MSY-010", "CUST-11", "Misc", "Do you sell gift cards?", "Carrier pigeon",
         "2026-11-23", "Done?", "", "Shipping stuff"],
        # line 14: personal data in the message -> warning (kept, masked later)
        ["MSY-011", "CUST-12", "Card issue", "Please call me on +91 98765 43210 or email "
         "jane.doe@example.com. My card 4111 1111 1111 1111 was charged twice.", "Email",
         "2026-11-24", "Open", "", ""],
        # line 15: very long message -> warning (kept)
        ["MSY-012", "CUST-13", "Long", long_msg, "Email", "2026-11-24", "Open", "", ""],
        # line 16: emoji and non-English characters -> valid
        ["MSY-013", "CUST-14", "Thanks", "Great service 😊 — merci beaucoup! धन्यवाद", "Social",
         "2026-11-25", "Resolved", "2026-11-25 18:00", "Other"],
        # line 17: symbols only -> rejected
        ["MSY-014", "CUST-15", "???", "?!?! ... !!!", "Chat", "2026-11-25", "Open", "", ""],
        # line 18: 'N/A' message -> treated as empty -> rejected
        ["MSY-015", "CUST-16", "N/A", "N/A", "Chat", "2026-11-26", "Open", "", ""],
        # line 19: resolved status without resolved date -> warning
        ["MSY-016", "CUST-17", "Account", "Please delete my account.", "Web Form",
         "2026-11-26", "Resolved", "", "Account and Login"],
    ]
    headers = ["Ticket ID", "Customer ID", "Subject", "Description", "Channel", "Created At",
               "Status", "Resolved At", "Category"]
    return pd.DataFrame(rows, columns=headers)


def main() -> None:
    config.SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_tickets(n=3000, seed=config.RANDOM_SEED)
    df.to_csv(config.SAMPLE_TICKETS_CSV, index=False)
    build_template().to_csv(config.UPLOAD_TEMPLATE_CSV, index=False)
    build_messy_demo().to_csv(config.MESSY_DEMO_CSV, index=False)
    for p in (config.SAMPLE_TICKETS_CSV, config.UPLOAD_TEMPLATE_CSV, config.MESSY_DEMO_CSV):
        print(f"wrote {p.relative_to(config.PROJECT_ROOT)}  ({p.stat().st_size / 1024:.1f} KB)")
    print(f"sample tickets: {len(df):,} rows")


if __name__ == "__main__":
    main()
