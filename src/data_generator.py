"""
Synthetic Support Ticket Generator for Multi-Label Intent Classification

Generates realistic support tickets with multiple intent labels for training.
Labels: billing, account, api, technical, shipping, refund, login, password, upgrade, cancel
"""

import random
import csv
from pathlib import Path
from typing import List, Tuple

# Intent categories with template phrases
INTENT_TEMPLATES = {
    "billing": [
        "I was charged twice for my subscription",
        "My credit card was declined but I have funds",
        "I need an invoice for my recent purchase",
        "Why was I charged {amount} dollars?",
        "The billing amount doesn't match the quoted price",
        "I see an unauthorized charge on my statement",
        "Can you update my payment method?",
        "I need to change my billing address",
        "When will my payment be processed?",
        "I have a question about my bill",
        "The payment failed but money was deducted",
        "I need a receipt for tax purposes",
    ],
    "account": [
        "I want to update my account information",
        "How do I change my email address?",
        "I need to update my phone number",
        "My account settings are not saving",
        "I want to add a team member to my account",
        "How do I verify my account?",
        "I need to merge two accounts",
        "My account profile shows wrong information",
        "How do I change my account name?",
        "I want to switch to a business account",
    ],
    "api": [
        "The API is returning 500 errors",
        "I'm getting rate limited on the API",
        "How do I authenticate with the API?",
        "The API response is taking too long",
        "I need help with API integration",
        "My API key stopped working",
        "The webhook is not receiving events",
        "API documentation is unclear about {endpoint}",
        "I'm getting CORS errors with the API",
        "The API returned unexpected data format",
        "How do I increase my API rate limits?",
        "API endpoint /v2/users is not responding",
    ],
    "technical": [
        "The website is loading very slowly",
        "I'm experiencing frequent timeouts",
        "The mobile app crashes when I open it",
        "Features are not working on Safari browser",
        "I can't download my files",
        "The sync feature is not working",
        "Error message keeps appearing: {error}",
        "The dashboard is showing incorrect data",
        "Export function is broken",
        "Search functionality returns no results",
        "The app freezes when uploading large files",
        "Getting a blank screen after update",
    ],
    "shipping": [
        "Where is my order?",
        "My package shows delivered but I didn't receive it",
        "I need to change the delivery address",
        "Can I get express shipping?",
        "The tracking number is not working",
        "My order arrived damaged",
        "How long does shipping take to {country}?",
        "I want to return the item",
        "Can I pick up from a local store?",
        "The shipping cost seems too high",
    ],
    "refund": [
        "I want a refund for my purchase",
        "When will I receive my refund?",
        "The refund amount is incorrect",
        "I was promised a refund but haven't received it",
        "How do I request a refund?",
        "My refund was denied unfairly",
        "Can I get a partial refund?",
        "The product didn't match the description, I want money back",
        "I returned the item weeks ago but no refund yet",
        "Please process my refund request urgently",
    ],
    "login": [
        "I can't log into my account",
        "The login page shows an error",
        "My session keeps expiring",
        "I'm locked out of my account",
        "Two-factor authentication is not working",
        "I can't receive the login verification code",
        "The login button is not responding",
        "It says my account doesn't exist but it does",
        "I'm stuck in a login loop",
        "SSO login is failing",
    ],
    "password": [
        "I forgot my password",
        "Password reset email is not arriving",
        "I can't set a new password",
        "My password is not being accepted",
        "How do I change my password?",
        "The password requirements are too strict",
        "I think someone changed my password",
        "Password reset link has expired",
        "I want to enable stronger password security",
        "The new password I set is not working",
    ],
    "upgrade": [
        "I want to upgrade to the premium plan",
        "What features are included in the pro plan?",
        "How do I upgrade my subscription?",
        "Can I get a trial of the enterprise plan?",
        "I need more storage space",
        "What's the price difference between plans?",
        "Can I upgrade just for one month?",
        "I want to add more user seats",
        "Is there a discount for annual upgrade?",
        "My upgrade is not reflecting in my account",
    ],
    "cancel": [
        "I want to cancel my subscription",
        "How do I cancel my account?",
        "Please stop billing me",
        "I no longer need this service",
        "Cancel my order immediately",
        "How do I turn off auto-renewal?",
        "I want to downgrade instead of cancel",
        "What happens to my data if I cancel?",
        "Can I pause my subscription instead?",
        "I cancelled but was still charged",
    ],
}

# Phrases that add context/emotion
CONTEXT_ADDITIONS = [
    "This is urgent!",
    "I've been waiting for days.",
    "Please help.",
    "This is very frustrating.",
    "I need this resolved ASAP.",
    "Can someone please assist?",
    "I'm a long-time customer.",
    "This is affecting my business.",
    "I've tried everything.",
    "Please prioritize this.",
    "",
    "",
    "",  # Empty for variety
]

# Placeholder values
PLACEHOLDER_VALUES = {
    "amount": ["50", "99", "149", "200", "499"],
    "endpoint": ["users", "orders", "payments", "webhooks", "auth"],
    "error": ["ERR_CONNECTION_REFUSED", "TIMEOUT", "NULL_POINTER", "403 FORBIDDEN"],
    "country": ["Canada", "UK", "Australia", "Germany", "Japan"],
}


def fill_placeholders(text: str) -> str:
    """Replace {placeholder} with random values."""
    for key, values in PLACEHOLDER_VALUES.items():
        if f"{{{key}}}" in text:
            text = text.replace(f"{{{key}}}", random.choice(values))
    return text


def generate_ticket(
    min_intents: int = 1, max_intents: int = 3
) -> Tuple[str, List[str]]:
    """Generate a single support ticket with multiple intents."""
    # Select number of intents (weighted toward 1-2)
    weights = [0.5, 0.35, 0.15] if max_intents >= 3 else [0.6, 0.4]
    num_intents = random.choices(
        range(min_intents, min(max_intents + 1, 4)), weights=weights[: max_intents]
    )[0]

    # Select random intents
    selected_intents = random.sample(list(INTENT_TEMPLATES.keys()), num_intents)

    # Generate text from each intent
    text_parts = []
    for intent in selected_intents:
        template = random.choice(INTENT_TEMPLATES[intent])
        text_parts.append(fill_placeholders(template))

    # Optionally add context
    if random.random() > 0.5:
        text_parts.append(random.choice(CONTEXT_ADDITIONS))

    # Shuffle and join
    random.shuffle(text_parts)
    ticket_text = " ".join(filter(None, text_parts))

    return ticket_text, sorted(selected_intents)


def generate_dataset(
    num_samples: int = 10000,
    output_path: str = "data/synthetic_tickets.csv",
    min_intents: int = 1,
    max_intents: int = 3,
    seed: int = 42,
) -> str:
    """
    Generate a synthetic dataset of support tickets.

    Args:
        num_samples: Number of tickets to generate
        output_path: Path to save the CSV file
        min_intents: Minimum number of intents per ticket
        max_intents: Maximum number of intents per ticket
        seed: Random seed for reproducibility

    Returns:
        Path to the generated CSV file
    """
    random.seed(seed)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["ticket_text", "intents"])

        for _ in range(num_samples):
            text, intents = generate_ticket(min_intents, max_intents)
            writer.writerow([text, "|".join(intents)])

    print(f"Generated {num_samples} tickets -> {output_path}")
    return str(output_path)


def load_dataset(csv_path: str) -> Tuple[List[str], List[List[str]]]:
    """
    Load dataset from CSV file.

    Args:
        csv_path: Path to the CSV file

    Returns:
        Tuple of (texts, labels) where labels is a list of label lists
    """
    texts = []
    labels = []

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            texts.append(row["ticket_text"])
            labels.append(row["intents"].split("|"))

    return texts, labels


if __name__ == "__main__":
    # Generate the dataset
    generate_dataset(num_samples=10000)

    # Verify by loading and showing stats
    texts, labels = load_dataset("data/synthetic_tickets.csv")
    print(f"\nDataset statistics:")
    print(f"  Total tickets: {len(texts)}")

    # Count intent distribution
    from collections import Counter

    all_intents = [intent for label_list in labels for intent in label_list]
    intent_counts = Counter(all_intents)
    print(f"  Intent distribution:")
    for intent, count in sorted(intent_counts.items()):
        print(f"    {intent}: {count}")

    # Count multi-label distribution
    label_counts = Counter(len(l) for l in labels)
    print(f"  Labels per ticket:")
    for num_labels, count in sorted(label_counts.items()):
        print(f"    {num_labels} labels: {count} tickets")
