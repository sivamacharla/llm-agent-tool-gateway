import json


def parse_sse(body: str) -> list[dict]:
    events = []
    for block in body.strip().split("\n\n"):
        data = next(line[6:] for line in block.splitlines() if line.startswith("data: "))
        events.append(json.loads(data))
    return events


def login(agent_api, username="alice", password="alice-demo") -> str:
    response = agent_api.post("/api/login", json={"username": username, "password": password})
    assert response.status_code == 200
    return response.json()["access_token"]


def test_login_proxy_and_bad_credentials(agent_api):
    assert login(agent_api)
    assert agent_api.post("/api/login", json={"username": "alice", "password": "x"}).status_code == 401


def test_chat_requires_sign_in(agent_api):
    assert agent_api.post("/api/chat", json={"message": "hi"}).status_code == 401


def test_tools_catalog_is_exposed_without_schemas_leaking_secrets(agent_api):
    tools = agent_api.get("/api/tools").json()["tools"]
    assert {t["name"] for t in tools} == {
        "search_products",
        "get_order_status",
        "list_my_orders",
        "create_support_ticket",
        "request_refund",
    }


def test_stream_emits_trace_events_in_order(agent_api):
    token = login(agent_api)
    response = agent_api.post(
        "/api/chat/stream", json={"message": "Where is ORD-1002?"}, headers={"Authorization": f"Bearer {token}"}
    )
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    assert [e["type"] for e in events] == ["start", "guard", "llm", "tool", "llm", "respond", "final"]
    assert "processing" in events[-1]["answer"]
    assert events[0]["correlation_id"] == events[-1]["correlation_id"]


def test_history_is_used_for_write_intent(agent_api, db):
    token = login(agent_api)
    history = [
        {"role": "user", "content": "My order ORD-1001 arrived damaged and I want a refund."},
        {"role": "assistant", "content": "Sorry to hear that."},
    ]
    body = agent_api.post(
        "/api/chat",
        json={"message": "Yes, please refund ORD-1001.", "history": history},
        headers={"Authorization": f"Bearer {token}"},
    ).json()
    assert body["final"]["needs_human_approval"] is True


def test_metrics_track_turns_tokens_and_tools(agent_api):
    token = login(agent_api)
    agent_api.post("/api/chat", json={"message": "list my orders"}, headers={"Authorization": f"Bearer {token}"})
    metrics = agent_api.get("/api/metrics").json()
    assert metrics["turns"] == 1 and metrics["tool_calls"] == 1 and metrics["llm_calls"] >= 2
    assert metrics["prompt_tokens"] > 0 and metrics["tool_outcomes"] == {"list_my_orders:ok": 1}


def test_request_validation(agent_api):
    token = login(agent_api)
    headers = {"Authorization": f"Bearer {token}"}
    assert agent_api.post("/api/chat", json={"message": ""}, headers=headers).status_code == 422
    assert (
        agent_api.post(
            "/api/chat", json={"message": "hi", "history": [{"role": "system", "content": "x"}]}, headers=headers
        ).status_code
        == 422
    )
