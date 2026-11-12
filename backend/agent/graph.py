"""The agent as a LangGraph state machine.

START -> guard --(blocked)--> END
           |
           v
         agent <------+          agent: LLM plans the next step with function calling
           |          |
 (tool calls)         |
           v          |
         tools -------+          tools: policy check, then a gateway call, for each proposed call
           |
 (no tool calls / budget spent)
           v
        respond -> END           respond: JSON Schema structured final reply
"""

from __future__ import annotations

import json
import operator
import threading
import time
import uuid
from collections.abc import Iterator
from typing import Annotated, Any, TypedDict

from jsonschema import Draft202012Validator
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from .config import AgentSettings
from .gateway_client import GatewayClient
from .guardrails import REFUSAL, screen_input
from .llm import RESPONSE_SCHEMA, OpenAILLM, RuleBasedLLM
from .policy import ToolPolicy
from .telemetry import Stats, tracer

RESPONSE_VALIDATOR = Draft202012Validator(RESPONSE_SCHEMA)
CATALOG_TTL_SECONDS = 300


class AgentState(TypedDict):
    messages: list[dict]  # OpenAI chat format, without the system prompt
    user_text: str  # everything the user wrote this session; write actions must trace back to it
    trace: Annotated[list[dict], operator.add]
    tool_calls: int
    write_calls: int
    final: dict | None


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


class AgentRuntime:
    def __init__(self, settings: AgentSettings, llm, gateway: GatewayClient, stats: Stats | None = None):
        self.settings = settings
        self.llm = llm
        self.gateway = gateway
        self.stats = stats or Stats()
        self._catalog: list[dict] | None = None
        self._catalog_at = 0.0
        self._lock = threading.Lock()
        self.graph = self._build()

    @classmethod
    def from_settings(cls, settings: AgentSettings) -> AgentRuntime:
        llm = RuleBasedLLM() if settings.offline else OpenAILLM(settings.openai_api_key, settings.openai_model)
        gateway = GatewayClient(
            settings.gateway_url, settings.client_id, settings.client_secret, timeout=settings.gateway_timeout_seconds
        )
        return cls(settings, llm, gateway)

    def catalog(self) -> list[dict]:
        """The tool catalog comes from the gateway (filtered to this client's scopes), cached briefly."""
        with self._lock:
            if self._catalog is None or time.time() - self._catalog_at > CATALOG_TTL_SECONDS:
                self._catalog = self.gateway.catalog()
                self._catalog_at = time.time()
            return self._catalog

    def policy(self) -> ToolPolicy:
        return ToolPolicy(
            self.catalog(), max_tool_calls=self.settings.max_tool_calls, max_write_calls=self.settings.max_write_calls
        )

    # ---- nodes -------------------------------------------------------------------------------------------

    def _guard(self, state: AgentState) -> dict:
        with tracer.start_as_current_span("agent.guard") as span:
            result = screen_input(state["messages"][-1]["content"])
            span.set_attribute("guard.blocked", result.blocked)
            event = {"type": "guard", "status": "blocked" if result.blocked else "passed", "reasons": result.reasons}
            if not result.blocked:
                return {"trace": [event]}
            self.stats.incr("guardrail_blocks")
            span.set_attribute("guard.reasons", result.reasons)
            final = {
                "answer": REFUSAL,
                "actions_taken": [],
                "needs_human_approval": False,
                "follow_up_questions": [],
                "blocked": True,
            }
            return {"trace": [event], "final": final}

    def _agent(self, state: AgentState) -> dict:
        catalog = self.catalog()  # fetched (or cached) outside the timer so latency reflects the LLM call only
        with tracer.start_as_current_span("agent.llm") as span:
            start = time.perf_counter()
            turn = self.llm.chat(state["messages"], catalog)
            elapsed = _ms(start)
            span.set_attributes(
                {
                    "gen_ai.request.model": turn.model or self.llm.name,
                    "gen_ai.usage.input_tokens": turn.prompt_tokens,
                    "gen_ai.usage.output_tokens": turn.completion_tokens,
                    "agent.tool_calls": len(turn.tool_calls),
                }
            )
        self.stats.llm(turn.prompt_tokens, turn.completion_tokens, elapsed, turn.model or self.llm.name)
        message: dict[str, Any] = {"role": "assistant", "content": turn.content}
        if turn.tool_calls:
            message["tool_calls"] = [
                {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": tc.arguments}}
                for tc in turn.tool_calls
            ]
        event = {
            "type": "llm",
            "model": turn.model or self.llm.name,
            "prompt_tokens": turn.prompt_tokens,
            "completion_tokens": turn.completion_tokens,
            "latency_ms": elapsed,
            "tool_calls": [tc.name for tc in turn.tool_calls],
        }
        return {"messages": [*state["messages"], message], "trace": [event]}

    def _tools(self, state: AgentState, config: RunnableConfig) -> dict:
        cfg = config["configurable"]
        policy = self.policy()
        calls, writes = state["tool_calls"], state["write_calls"]
        new_messages, events = [], []
        for tc in state["messages"][-1].get("tool_calls", []):
            name, raw = tc["function"]["name"], tc["function"]["arguments"]
            with tracer.start_as_current_span("agent.tool") as span:
                span.set_attribute("tool.name", name)
                decision, args = policy.check(
                    name, raw, user_text=state["user_text"], calls_so_far=calls, writes_so_far=writes
                )
                calls += 1
                if not decision.allowed:
                    span.set_attributes({"tool.outcome": "policy_denied", "policy.reason": decision.reason})
                    self.stats.tool(name, "policy_denied")
                    payload = {"tool": name, "ok": False, "error": f"policy_denied: {decision.reason}"}
                    events.append({"type": "policy_denied", "tool": name, "reason": decision.reason, "arguments": args})
                else:
                    write = policy.is_write(name)
                    writes += int(write)
                    start = time.perf_counter()
                    payload = self.gateway.invoke(
                        name,
                        args,
                        user_token=cfg["user_token"],
                        correlation_id=cfg["correlation_id"],
                        idempotency_key=f"{cfg['correlation_id']}:{tc['id']}" if write else None,
                    )
                    elapsed = _ms(start)
                    outcome = "ok" if payload.get("ok") else f"error_{payload.get('status')}"
                    span.set_attributes({"tool.outcome": outcome, "tool.status": payload.get("status") or 0})
                    self.stats.tool(name, outcome, elapsed)
                    events.append(
                        {
                            "type": "tool",
                            "tool": name,
                            "arguments": args,
                            "ok": bool(payload.get("ok")),
                            "status": payload.get("status"),
                            "latency_ms": elapsed,
                            "requires_approval": bool(payload.get("requires_approval")),
                            "error": payload.get("error"),
                        }
                    )
            content = json.dumps(payload, default=str)
            if len(content) > self.settings.tool_result_max_chars:
                content = json.dumps(
                    {
                        "tool": name,
                        "ok": payload.get("ok", False),
                        "truncated": True,
                        "preview": content[: self.settings.tool_result_max_chars],
                    }
                )
            new_messages.append({"role": "tool", "tool_call_id": tc["id"], "content": content})
        return {
            "messages": [*state["messages"], *new_messages],
            "trace": events,
            "tool_calls": calls,
            "write_calls": writes,
        }

    def _respond(self, state: AgentState) -> dict:
        with tracer.start_as_current_span("agent.respond") as span:
            start = time.perf_counter()
            try:
                final, usage = self.llm.respond(state["messages"])
                errors = [e.message for e in RESPONSE_VALIDATOR.iter_errors(final)]
            except (ValueError, TypeError) as exc:  # malformed JSON from the model
                final, usage, errors = {}, None, [str(exc)]
            elapsed = _ms(start)
            if usage:
                self.stats.llm(usage.prompt_tokens, usage.completion_tokens, elapsed, usage.model or self.llm.name)
            if errors:
                span.set_attribute("agent.schema_fallback", True)
                final = {
                    "answer": "Sorry, I couldn't put together a reliable answer. Please try again.",
                    "actions_taken": [],
                    "needs_human_approval": False,
                    "follow_up_questions": [],
                }
            # Approval status comes from the gateway's tool results, never from what the model claims.
            final["needs_human_approval"] = any(
                e.get("requires_approval") and e.get("ok") for e in state["trace"] if e.get("type") == "tool"
            )
        return {
            "final": final,
            "trace": [
                {
                    "type": "respond",
                    "latency_ms": elapsed,
                    "schema_valid": not errors,
                    "prompt_tokens": usage.prompt_tokens if usage else 0,
                    "completion_tokens": usage.completion_tokens if usage else 0,
                }
            ],
        }

    # ---- graph -------------------------------------------------------------------------------------------

    def _build(self):
        graph = StateGraph(AgentState)
        graph.add_node("guard", self._guard)
        graph.add_node("agent", self._agent)
        graph.add_node("tools", self._tools)
        graph.add_node("respond", self._respond)
        graph.add_edge(START, "guard")
        graph.add_conditional_edges("guard", lambda s: END if s.get("final") else "agent", ["agent", END])
        graph.add_conditional_edges(
            "agent",
            lambda s: (
                "tools"
                if s["messages"][-1].get("tool_calls") and s["tool_calls"] < self.settings.max_tool_calls
                else "respond"
            ),
            ["tools", "respond"],
        )
        graph.add_edge("tools", "agent")
        graph.add_edge("respond", END)
        return graph.compile()

    def run(
        self, message: str, history: list[dict], user_token: str, correlation_id: str | None = None
    ) -> Iterator[dict]:
        """Run one turn, yielding trace events as each node completes, then the final reply."""
        correlation_id = correlation_id or uuid.uuid4().hex
        messages = [{"role": m["role"], "content": m["content"]} for m in history[-10:]] + [
            {"role": "user", "content": message}
        ]
        user_text = "\n".join(m["content"] for m in messages if m["role"] == "user")
        state: AgentState = {
            "messages": messages,
            "user_text": user_text,
            "trace": [],
            "tool_calls": 0,
            "write_calls": 0,
            "final": None,
        }
        config = {
            "configurable": {"user_token": user_token, "correlation_id": correlation_id},
            "recursion_limit": 4 * self.settings.max_tool_calls + 10,
        }
        self.stats.incr("turns")
        with tracer.start_as_current_span("agent.turn") as span:
            span.set_attribute("agent.correlation_id", correlation_id)
            start = time.perf_counter()
            yield {"type": "start", "correlation_id": correlation_id}
            final = None
            for update in self.graph.stream(state, config=config, stream_mode="updates"):
                for node_update in update.values():
                    if not node_update:
                        continue
                    for event in node_update.get("trace", []):
                        yield {**event, "type": event["type"]}
                    if node_update.get("final"):
                        final = node_update["final"]
            span.set_attribute("agent.latency_ms", _ms(start))
            yield {"type": "final", "correlation_id": correlation_id, "latency_ms": _ms(start), **(final or {})}
