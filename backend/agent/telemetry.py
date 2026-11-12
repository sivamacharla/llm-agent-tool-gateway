"""OpenTelemetry tracing and metrics, plus an in-process stats snapshot for the UI and tests.

Spans follow the OpenTelemetry GenAI semantic conventions where they apply
(`gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`).
"""

from __future__ import annotations

import threading
from collections import Counter

from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

_configured = False


def setup_telemetry(service_name: str, exporter: str = "none", endpoint: str | None = None) -> None:
    global _configured
    if _configured:
        return
    resource = Resource.create({"service.name": service_name})
    provider = TracerProvider(resource=resource)
    if exporter == "otlp":
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        url = f"{endpoint.rstrip('/')}/v1/traces" if endpoint else None
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=url)))
    elif exporter == "console":
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(provider)
    metrics.set_meter_provider(MeterProvider(resource=resource))
    _configured = True


tracer = trace.get_tracer("llm-agent")
meter = metrics.get_meter("llm-agent")
token_counter = meter.create_counter("gen_ai.client.token.usage", unit="{token}", description="LLM tokens used")
llm_latency = meter.create_histogram("gen_ai.client.operation.duration", unit="ms", description="LLM call latency")
tool_latency = meter.create_histogram("agent.tool.duration", unit="ms", description="Tool call latency")
tool_calls = meter.create_counter("agent.tool.calls", description="Tool calls by tool and outcome")
guard_blocks = meter.create_counter("agent.guardrail.blocks", description="Requests blocked by input guardrails")


class Stats:
    """Thread-safe aggregate counters exposed at /api/metrics."""

    def __init__(self):
        self._lock = threading.Lock()
        self.counts: Counter = Counter()
        self.tool_outcomes: Counter = Counter()
        self.llm_ms_total = 0.0
        self.tool_ms_total = 0.0

    def llm(self, prompt_tokens: int, completion_tokens: int, ms: float, model: str) -> None:
        with self._lock:
            self.counts["llm_calls"] += 1
            self.counts["prompt_tokens"] += prompt_tokens
            self.counts["completion_tokens"] += completion_tokens
            self.llm_ms_total += ms
        token_counter.add(prompt_tokens, {"gen_ai.token.type": "input", "gen_ai.request.model": model})
        token_counter.add(completion_tokens, {"gen_ai.token.type": "output", "gen_ai.request.model": model})
        llm_latency.record(ms, {"gen_ai.request.model": model})

    def tool(self, name: str, outcome: str, ms: float = 0.0) -> None:
        with self._lock:
            self.tool_outcomes[f"{name}:{outcome}"] += 1
            self.counts["tool_calls"] += 1
            self.tool_ms_total += ms
        tool_calls.add(1, {"tool": name, "outcome": outcome})
        if ms:
            tool_latency.record(ms, {"tool": name})

    def incr(self, key: str) -> None:
        with self._lock:
            self.counts[key] += 1
        if key == "guardrail_blocks":
            guard_blocks.add(1)

    def snapshot(self) -> dict:
        with self._lock:
            llm_calls, tool_count = self.counts["llm_calls"], self.counts["tool_calls"]
            return {
                **dict(self.counts),
                "avg_llm_latency_ms": round(self.llm_ms_total / llm_calls, 1) if llm_calls else 0.0,
                "avg_tool_latency_ms": round(self.tool_ms_total / tool_count, 1) if tool_count else 0.0,
                "tool_outcomes": dict(self.tool_outcomes),
            }
