"""The SupportIQ ticket CSV schema: columns, allowed values and accepted aliases."""
from __future__ import annotations

import re

# ----------------------------------------------------------------- columns
REQUIRED_COLUMNS = ["ticket_id", "message"]
OPTIONAL_COLUMNS = [
    "customer_id",
    "subject",
    "channel",
    "department",
    "created_at",
    "status",
    "resolved_at",
    "category",
]
ALL_COLUMNS = REQUIRED_COLUMNS + OPTIONAL_COLUMNS
DATE_COLUMNS = ["created_at", "resolved_at"]

COLUMN_DESCRIPTIONS = {
    "ticket_id": "Unique ticket reference, e.g. TKT-100001. Max 64 characters.",
    "message": "The customer's message. Required and must contain readable text.",
    "customer_id": "Customer or account reference (optional).",
    "subject": "Short subject line (optional).",
    "channel": "Where the ticket came from: Email, Web Form, Chat, Phone or Social Media.",
    "department": "Team the ticket is routed to (free text, optional).",
    "created_at": "When the ticket was opened. ISO format: YYYY-MM-DD or YYYY-MM-DD HH:MM[:SS].",
    "status": "Open, In Progress, Pending Customer, Resolved or Closed.",
    "resolved_at": "When the ticket was resolved (same date format). Only for Resolved/Closed.",
    "category": "Known issue category, if already labelled (optional; used for model evaluation).",
}

# Header aliases (compared after lower-casing and replacing spaces/dashes with "_").
COLUMN_ALIASES = {
    "ticket_id": ["id", "ticketid", "ticket", "ticket_no", "ticket_number", "reference", "ref_id"],
    "message": ["text", "description", "body", "ticket_description", "content", "customer_message"],
    "customer_id": ["customer", "customerid", "client_id", "account_id", "user_id"],
    "subject": ["title", "ticket_subject", "summary"],
    "channel": ["source", "ticket_channel", "contact_channel"],
    "department": ["team", "queue", "assigned_team"],
    "created_at": ["created", "date", "ticket_date", "created_date", "opened_at", "submitted_at"],
    "status": ["ticket_status", "state"],
    "resolved_at": ["resolved", "resolution_date", "closed_at", "resolved_date"],
    "category": ["label", "issue_category", "ticket_category", "type", "ticket_type"],
}

# ----------------------------------------------------------- allowed values
CATEGORIES = [
    "Payment and Billing",
    "Delivery and Shipping",
    "Refund and Returns",
    "Technical Issues",
    "Account and Login",
    "Product Complaints",
    "Subscription Issues",
    "Other",
]
STATUSES = ["Open", "In Progress", "Pending Customer", "Resolved", "Closed"]
RESOLVED_STATUSES = {"Resolved", "Closed"}
CHANNELS = ["Email", "Web Form", "Chat", "Phone", "Social Media"]

STATUS_ALIASES = {
    "open": "Open", "new": "Open",
    "in progress": "In Progress", "in-progress": "In Progress", "inprogress": "In Progress",
    "working": "In Progress", "assigned": "In Progress",
    "pending": "Pending Customer", "pending customer": "Pending Customer",
    "pending customer response": "Pending Customer", "waiting on customer": "Pending Customer",
    "resolved": "Resolved", "solved": "Resolved",
    "closed": "Closed",
}
CHANNEL_ALIASES = {
    "email": "Email", "e-mail": "Email", "mail": "Email",
    "web form": "Web Form", "webform": "Web Form", "web": "Web Form", "form": "Web Form",
    "website": "Web Form",
    "chat": "Chat", "live chat": "Chat", "livechat": "Chat",
    "phone": "Phone", "call": "Phone", "telephone": "Phone",
    "social media": "Social Media", "social": "Social Media", "twitter": "Social Media",
    "facebook": "Social Media", "instagram": "Social Media",
}

MISSING_TOKENS = {"", "nan", "null", "none", "n/a", "na", "-"}

ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?$")


def normalise_header(name: str) -> str:
    return re.sub(r"[\s\-]+", "_", str(name).strip().lower())


def resolve_column(name: str) -> str | None:
    """Map a raw header to a canonical column name, or None if unknown."""
    key = normalise_header(name)
    if key in ALL_COLUMNS:
        return key
    for canonical, aliases in COLUMN_ALIASES.items():
        if key in aliases:
            return canonical
    return None


def _category_key(value: str) -> str:
    v = value.lower().replace("&", "and")
    v = re.sub(r"[^a-z ]+", " ", v)
    return re.sub(r"\s+", " ", v).strip()


_CATEGORY_LOOKUP = {_category_key(c): c for c in CATEGORIES}
_CATEGORY_LOOKUP.update({
    "payment": "Payment and Billing", "billing": "Payment and Billing",
    "billing inquiry": "Payment and Billing", "payment issue": "Payment and Billing",
    "delivery": "Delivery and Shipping", "shipping": "Delivery and Shipping",
    "refund": "Refund and Returns", "refunds": "Refund and Returns", "returns": "Refund and Returns",
    "refund request": "Refund and Returns",
    "technical": "Technical Issues", "technical issue": "Technical Issues", "tech": "Technical Issues",
    "account": "Account and Login", "login": "Account and Login",
    "product complaint": "Product Complaints", "complaint": "Product Complaints",
    "subscription": "Subscription Issues", "subscription issue": "Subscription Issues",
})


def normalise_category(value: str) -> str | None:
    return _CATEGORY_LOOKUP.get(_category_key(value))


def normalise_status(value: str) -> str | None:
    return STATUS_ALIASES.get(value.strip().lower())


def normalise_channel(value: str) -> str | None:
    return CHANNEL_ALIASES.get(value.strip().lower())
