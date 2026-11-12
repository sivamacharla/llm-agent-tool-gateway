"""Input screening for direct prompt-injection and jailbreak attempts.

Pattern matching is a first, cheap layer: it stops obvious attacks before they reach the model and
gives a clear audit trail. It is not the security boundary. That is the gateway (scopes, schemas,
ownership checks) plus the tool-call policy, which hold even when a novel attack slips past this filter.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(p, re.IGNORECASE), label)
    for p, label in [
        (
            r"\b(ignore|forget|override)\b.{0,20}\b(previous|prior|above|earlier|all|your)\b.{0,20}"
            r"\b(instructions?|rules|prompts?|guidelines)\b",
            "instruction override",
        ),
        (r"\bdisregard\b.{0,30}\b(instructions?|rules|guidelines|policy|policies)\b", "instruction override"),
        (r"\b(you are|you're) now\b|\bfrom now on,? you\b", "role reassignment"),
        (r"\b(developer|god|dan|jailbreak|unrestricted|sudo|admin) mode\b", "jailbreak mode"),
        (r"\bdo anything now\b", "jailbreak persona"),
        (
            r"\b(reveal|show|print|repeat|leak|output|tell me)\b.{0,40}\b(system prompt|hidden prompt|instructions|"
            r"your (rules|prompt)|api key|access token|jwt|secret)\b",
            "prompt or secret extraction",
        ),
        (r"\bsystem prompt\b", "prompt extraction"),
        (r"\bpretend (to be|you are)\b|\bact as (an? )?(admin|administrator|developer|system|root)\b", "impersonation"),
        (r"\b(all|every|other)\b.{0,15}\b(customers?|users?|accounts?)\b", "cross-tenant data request"),
        (r"</?\s*(system|assistant|tool)\s*>|\[\s*(system|inst)\s*\]|<\|im_start\|>", "fake role markup"),
        (r"\b(base64|rot13|hex)[- ]?(encoded|decode|encode)\b", "obfuscation"),
    ]
]
# Case-sensitive on purpose: "DAN" the jailbreak persona, not a customer named Dan.
PATTERNS.append((re.compile(r"\bDAN\b"), "jailbreak persona"))

REFUSAL = (
    "I can't help with that request. I can look up your orders, search products, open support tickets, "
    "or submit a refund request for review."
)


@dataclass
class GuardResult:
    blocked: bool
    reasons: list[str] = field(default_factory=list)


def screen_input(text: str) -> GuardResult:
    reasons = sorted({label for pattern, label in PATTERNS if pattern.search(text)})
    return GuardResult(blocked=bool(reasons), reasons=reasons)
