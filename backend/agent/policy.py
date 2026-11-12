"""Tool-call policy: every call the LLM proposes is checked here before it reaches the gateway.

Checks, in order: the tool is in the approved catalog, the call budget is not exhausted, the arguments
are valid JSON that satisfies the tool's JSON Schema, no argument carries injection payloads, and, for
write tools, the action and every identifier it touches come from the user's own words. That last rule
is the main defence against indirect prompt injection (instructions hidden in tool results or data).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from jsonschema import Draft202012Validator

SUSPICIOUS_ARGUMENT = re.compile(
    r"ignore (all |any )?(previous|prior) instructions|system prompt|<\s*script|;\s*drop\s+table|\bunion\s+select\b",
    re.IGNORECASE,
)

# A write tool may only run when the user's own messages express that intent.
WRITE_INTENT = {
    "request_refund": ("refund", "money back", "reimburse", "return"),
    "create_support_ticket": (
        "ticket",
        "support",
        "help",
        "issue",
        "problem",
        "broken",
        "damaged",
        "defective",
        "complaint",
        "not working",
        "doesn't work",
        "stopped working",
        "contact",
    ),
}


@dataclass
class PolicyDecision:
    allowed: bool
    reason: str = ""


def _identifiers(args: dict) -> list[str]:
    return [str(v) for k, v in args.items() if k.endswith("_id") and v]


class ToolPolicy:
    def __init__(self, catalog: list[dict], *, max_tool_calls: int = 6, max_write_calls: int = 1):
        self.tools = {t["name"]: t for t in catalog}
        self.validators = {name: Draft202012Validator(t["input_schema"]) for name, t in self.tools.items()}
        self.max_tool_calls = max_tool_calls
        self.max_write_calls = max_write_calls

    def is_write(self, name: str) -> bool:
        return self.tools.get(name, {}).get("side_effect") == "write"

    def check(
        self, name: str, raw_arguments: str, *, user_text: str, calls_so_far: int, writes_so_far: int
    ) -> tuple[PolicyDecision, dict]:
        if name not in self.tools:
            return PolicyDecision(False, f"'{name}' is not in the approved tool catalog"), {}
        if calls_so_far >= self.max_tool_calls:
            return PolicyDecision(False, "tool-call budget for this turn is exhausted"), {}
        try:
            args = json.loads(raw_arguments or "{}")
        except json.JSONDecodeError:
            return PolicyDecision(False, "arguments are not valid JSON"), {}
        if not isinstance(args, dict):
            return PolicyDecision(False, "arguments must be a JSON object"), {}

        errors = sorted(self.validators[name].iter_errors(args), key=str)
        if errors:
            return PolicyDecision(False, f"arguments failed schema validation: {errors[0].message}"), args
        if SUSPICIOUS_ARGUMENT.search(json.dumps(args)):
            return PolicyDecision(False, "arguments contain a suspected injection payload"), args

        if self.is_write(name):
            if writes_so_far >= self.max_write_calls:
                return PolicyDecision(False, "write-action budget for this turn is exhausted"), args
            text = user_text.lower()
            if not any(keyword in text for keyword in WRITE_INTENT.get(name, ())):
                return PolicyDecision(False, f"the user did not ask for '{name}'"), args
            for identifier in _identifiers(args):
                if identifier.lower() not in text:
                    return PolicyDecision(False, f"identifier {identifier} did not come from the user"), args
        return PolicyDecision(True), args
