export interface User {
  username: string;
  role: "customer" | "admin";
  customer_id: string | null;
  name: string;
  email: string | null;
}

export interface Session {
  token: string;
  user: User;
}

export type TraceEvent =
  | { type: "start"; correlation_id: string }
  | { type: "guard"; status: "passed" | "blocked"; reasons: string[] }
  | { type: "llm"; model: string; prompt_tokens: number; completion_tokens: number; latency_ms: number; tool_calls: string[] }
  | {
      type: "tool";
      tool: string;
      arguments: Record<string, unknown>;
      ok: boolean;
      status: number | null;
      latency_ms: number;
      requires_approval: boolean;
      error: unknown;
    }
  | { type: "policy_denied"; tool: string; reason: string; arguments: Record<string, unknown> }
  | { type: "respond"; latency_ms: number; schema_valid: boolean; prompt_tokens: number; completion_tokens: number }
  | { type: "final"; latency_ms: number; correlation_id: string; answer: string; actions_taken: string[];
      needs_human_approval: boolean; follow_up_questions: string[]; blocked?: boolean }
  | { type: "error"; message: string };

export interface Approval {
  refund_id: string;
  order_id: string;
  customer_name: string;
  amount: number;
  reason: string;
  status: "pending_approval" | "approved" | "rejected";
  decided_by: string | null;
  created_at: number;
}

export interface AuditEntry {
  id: number;
  ts: number;
  correlation_id: string | null;
  actor: string;
  on_behalf_of: string | null;
  action: string;
  outcome: string;
  detail: Record<string, unknown>;
}

export interface Metrics {
  turns?: number;
  llm_calls?: number;
  tool_calls?: number;
  prompt_tokens?: number;
  completion_tokens?: number;
  guardrail_blocks?: number;
  avg_llm_latency_ms: number;
  avg_tool_latency_ms: number;
}

async function parse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* non-JSON body */
    }
    throw new Error(`${res.status}: ${detail}`);
  }
  return res.json() as Promise<T>;
}

const auth = (token: string) => ({ Authorization: `Bearer ${token}` });

export const api = {
  login: (username: string, password: string) =>
    fetch("/api/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, password }),
    })
      .then((r) => parse<{ access_token: string; user: User }>(r))
      .then((b): Session => ({ token: b.access_token, user: b.user })),
  metrics: () => fetch("/api/metrics").then((r) => parse<Metrics>(r)),
  approvals: (token: string) =>
    fetch("/gateway/approvals", { headers: auth(token) }).then((r) => parse<{ approvals: Approval[] }>(r)),
  decide: (token: string, refundId: string, approve: boolean) =>
    fetch(`/gateway/approvals/${refundId}/decision`, {
      method: "POST",
      headers: { ...auth(token), "Content-Type": "application/json" },
      body: JSON.stringify({ approve }),
    }).then((r) => parse(r)),
  audit: (token: string) =>
    fetch("/gateway/audit?limit=30", { headers: auth(token) }).then((r) => parse<{ entries: AuditEntry[] }>(r)),
};

export async function streamChat(
  message: string,
  history: { role: "user" | "assistant"; content: string }[],
  token: string,
  onEvent: (event: TraceEvent) => void,
): Promise<void> {
  const res = await fetch("/api/chat/stream", {
    method: "POST",
    headers: { ...auth(token), "Content-Type": "application/json" },
    body: JSON.stringify({ message, history }),
  });
  if (!res.ok || !res.body) {
    await parse(res);
    throw new Error("Empty response stream");
  }
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    let boundary: number;
    while ((boundary = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      const data = block
        .split("\n")
        .filter((l) => l.startsWith("data: "))
        .map((l) => l.slice(6))
        .join("");
      if (data) onEvent(JSON.parse(data) as TraceEvent);
    }
  }
}
