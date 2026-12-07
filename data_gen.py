"""Deterministic synthetic support-ticket generator.

Every ticket is built from class-specific templates and vocabulary, so the
text genuinely carries the label signal (no real customer data anywhere).
The split is deterministic: every 5th ticket (by id) is held out as test,
and BOTH engines (Spark and local) use exactly this split.
"""
from __future__ import annotations

import random

CLASSES = ["billing", "technical", "account", "shipping"]

TEMPLATES = {
    "billing": [
        "I was charged twice for my {item} subscription this month and need a refund",
        "My invoice shows an incorrect amount for the {item} plan, please fix the billing",
        "Why did my credit card get charged {amount} for a cancelled order",
        "The payment for my {item} failed but the money was deducted from my account",
        "I need a copy of my receipt and an explanation of this unexpected charge",
        "My bill increased without notice and I want the extra fee reversed",
    ],
    "technical": [
        "The app crashes every time I try to upload a file on the {item} page",
        "I keep getting an error message when I log in to the {item} dashboard",
        "The website is very slow and pages time out during checkout",
        "After the update the {item} feature stopped working completely",
        "My screen freezes and shows a blank page when loading reports",
        "The software throws an exception and will not start on my laptop",
    ],
    "account": [
        "I forgot my password and the reset email never arrives",
        "Please update the email address on my account profile",
        "I cannot access my account because two factor authentication is locked",
        "How do I change my username and profile details",
        "My account was suspended and I need it reactivated",
        "I want to delete my account and remove my personal data",
    ],
    "shipping": [
        "My package has not arrived and the tracking shows it is delayed",
        "The delivery was sent to the wrong address and I need it redirected",
        "My order arrived damaged and the box was torn open",
        "Where is my parcel, it was supposed to arrive three days ago",
        "The courier left my shipment at the wrong house",
        "I need to change the delivery date for my incoming package",
    ],
}

ITEMS = ["premium", "family", "business", "starter", "annual", "monthly"]
AMOUNTS = ["$19", "$49", "$99", "$129", "$250"]


def generate(n_per_class: int = 80, seed: int = 42) -> list[dict]:
    """Return a list of {'id', 'text', 'label'} dicts, deterministic by seed."""
    rng = random.Random(seed)
    rows: list[dict] = []
    ticket_id = 0
    for label in CLASSES:
        for _ in range(n_per_class):
            text = rng.choice(TEMPLATES[label]).format(
                item=rng.choice(ITEMS), amount=rng.choice(AMOUNTS)
            )
            rows.append({"id": ticket_id, "text": text, "label": label})
            ticket_id += 1
    rng.shuffle(rows)
    # Re-assign ids after shuffle so the every-5th split is class-mixed.
    for i, row in enumerate(rows):
        row["id"] = i
    return rows


def split(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Deterministic split shared by both engines: id % 5 == 0 -> test."""
    train = [r for r in rows if r["id"] % 5 != 0]
    test = [r for r in rows if r["id"] % 5 == 0]
    return train, test


if __name__ == "__main__":
    data = generate()
    train, test = split(data)
    print(f"total={len(data)} train={len(train)} test={len(test)}")
    for row in data[:3]:
        print(row)
