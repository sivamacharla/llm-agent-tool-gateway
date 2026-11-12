"""The gateway is the security boundary: these tests hold no matter what the LLM does."""

import base64
import json

import jwt

from gateway.security import issue_token

from .conftest import AGENT_SECRET, client_token, user_token


def invoke(gateway, name, args, agent_token, user_tok, **headers):
    return gateway.post(
        f"/tools/{name}/invoke",
        json={"arguments": args},
        headers={"Authorization": f"Bearer {agent_token}", "X-User-Token": user_tok, **headers},
    )


def b64(obj) -> str:
    return base64.urlsafe_b64encode(json.dumps(obj).encode()).rstrip(b"=").decode()


# ---- OAuth2 client credentials -------------------------------------------------------------------------


def test_bad_client_secret_is_rejected(gateway):
    r = gateway.post(
        "/oauth/token",
        data={"grant_type": "client_credentials", "client_id": "support-agent", "client_secret": "wrong"},
    )
    assert r.status_code == 401


def test_unsupported_grant_type(gateway):
    r = gateway.post(
        "/oauth/token", data={"grant_type": "password", "client_id": "support-agent", "client_secret": AGENT_SECRET}
    )
    assert r.status_code == 400


def test_client_cannot_escalate_scopes(gateway):
    r = gateway.post(
        "/oauth/token",
        data={
            "grant_type": "client_credentials",
            "client_id": "support-agent",
            "client_secret": AGENT_SECRET,
            "scope": "orders:read approvals:write",
        },
    )
    assert r.status_code == 400 and r.json()["detail"]["error"] == "invalid_scope"


def test_catalog_is_filtered_to_granted_scopes(gateway):
    token = client_token(gateway, scope="orders:read")
    names = {t["name"] for t in gateway.get("/tools", headers={"Authorization": f"Bearer {token}"}).json()["tools"]}
    assert names == {"get_order_status", "list_my_orders"}


# ---- token verification ----------------------------------------------------------------------------------


def test_tools_reject_missing_forged_none_alg_expired_and_wrong_kind_tokens(gateway, gw_settings, alice):
    def get_tools(token):
        return gateway.get("/tools", headers={"Authorization": f"Bearer {token}"} if token else {}).status_code

    claims = {
        "iss": gw_settings.jwt_issuer,
        "aud": gw_settings.jwt_audience,
        "sub": "support-agent",
        "kind": "client",
        "scope": "orders:read",
        "iat": 1,
        "exp": 4102444800,
    }
    forged = jwt.encode(claims, "not-the-real-secret-" + "y" * 32, algorithm="HS256")
    none_alg = f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64(claims)}."
    expired = issue_token(gw_settings, subject="support-agent", kind="client", scopes=["orders:read"], ttl=-60)

    assert get_tools(None) == 401
    assert get_tools(forged) == 401
    assert get_tools(none_alg) == 401
    assert get_tools(expired) == 401
    assert get_tools(alice) == 401  # a user token is not a client token


def test_readonly_client_cannot_call_write_tools(gateway, alice):
    readonly = client_token(gateway, "readonly-agent", AGENT_SECRET + "-readonly")
    r = invoke(
        gateway,
        "create_support_ticket",
        {"subject": "Broken item", "description": "It arrived broken."},
        readonly,
        alice,
    )
    assert r.status_code == 403


def test_tools_require_a_customer_user_token(gateway, agent_token, admin):
    r = gateway.post(
        "/tools/list_my_orders/invoke", json={"arguments": {}}, headers={"Authorization": f"Bearer {agent_token}"}
    )
    assert r.status_code == 401
    assert invoke(gateway, "list_my_orders", {}, agent_token, admin).status_code == 403


# ---- schema validation, ownership, approvals -----------------------------------------------------------------


def test_schema_validation_rejects_injection_and_unknown_fields(gateway, agent_token, alice):
    sqli = invoke(gateway, "get_order_status", {"order_id": "ORD-1001' OR '1'='1"}, agent_token, alice)
    extra = invoke(gateway, "get_order_status", {"order_id": "ORD-1001", "customer_id": "C002"}, agent_token, alice)
    assert sqli.status_code == 422 and extra.status_code == 422
    assert invoke(gateway, "drop_tables", {}, agent_token, alice).status_code == 404


def test_cross_tenant_access_looks_identical_to_missing(gateway, agent_token, alice):
    bobs = invoke(gateway, "get_order_status", {"order_id": "ORD-1003"}, agent_token, alice)
    missing = invoke(gateway, "get_order_status", {"order_id": "ORD-9999"}, agent_token, alice)
    assert bobs.status_code == missing.status_code == 404
    assert "FedEx" not in bobs.text


def test_customers_only_see_their_own_orders(gateway, agent_token, alice):
    orders = invoke(gateway, "list_my_orders", {}, agent_token, alice).json()["result"]["orders"]
    assert {o["order_id"] for o in orders} == {"ORD-1001", "ORD-1002"}


def test_refunds_wait_for_a_human_approver(gateway, agent_token, alice, admin):
    r = invoke(
        gateway,
        "request_refund",
        {"order_id": "ORD-1001", "reason": "The laptop stand arrived bent."},
        agent_token,
        alice,
    )
    body = r.json()
    assert r.status_code == 200 and body["requires_approval"] is True
    assert body["result"]["status"] == "pending_approval"
    refund_id = body["result"]["refund_id"]

    # Neither the agent nor the customer can approve.
    assert gateway.get("/approvals", headers={"Authorization": f"Bearer {agent_token}"}).status_code == 401
    assert gateway.get("/approvals", headers={"Authorization": f"Bearer {alice}"}).status_code == 403

    pending = gateway.get("/approvals", headers={"Authorization": f"Bearer {admin}"}).json()["approvals"]
    assert pending[0]["refund_id"] == refund_id
    decide = f"/approvals/{refund_id}/decision"
    assert (
        gateway.post(decide, json={"approve": True}, headers={"Authorization": f"Bearer {admin}"}).json()["status"]
        == "approved"
    )
    assert (
        gateway.post(decide, json={"approve": False}, headers={"Authorization": f"Bearer {admin}"}).status_code == 409
    )


def test_refund_rules_are_enforced_server_side(gateway, agent_token):
    bob = user_token(gateway, "bob")
    cancelled = invoke(
        gateway, "request_refund", {"order_id": "ORD-1004", "reason": "Changed my mind entirely."}, agent_token, bob
    )
    too_much = invoke(
        gateway,
        "request_refund",
        {"order_id": "ORD-1003", "reason": "Keyboard keys are sticking.", "amount": 5000},
        agent_token,
        bob,
    )
    assert cancelled.status_code == 409 and too_much.status_code == 422


def test_idempotency_key_prevents_duplicate_writes(gateway, agent_token, alice, db):
    args = {"subject": "Headphones broken", "description": "The left ear cup stopped working."}
    first = invoke(gateway, "create_support_ticket", args, agent_token, alice, **{"Idempotency-Key": "abc-1"}).json()
    second = invoke(gateway, "create_support_ticket", args, agent_token, alice, **{"Idempotency-Key": "abc-1"}).json()
    assert first["result"]["ticket_id"] == second["result"]["ticket_id"] and second["idempotent_replay"]
    assert db.one("SELECT count(*) AS n FROM tickets")["n"] == 1


def test_audit_log_records_calls_and_masks_free_text(gateway, agent_token, alice, admin):
    invoke(
        gateway,
        "create_support_ticket",
        {"subject": "Webcam issue", "description": "Private details here."},
        agent_token,
        alice,
        **{"X-Correlation-ID": "corr-42"},
    )
    invoke(gateway, "get_order_status", {"order_id": "ORD-1003"}, agent_token, alice)
    entries = gateway.get("/audit", headers={"Authorization": f"Bearer {admin}"}).json()["entries"]
    ticket = next(e for e in entries if e["action"] == "tool.create_support_ticket")
    assert ticket["correlation_id"] == "corr-42" and ticket["on_behalf_of"] == "C001"
    assert ticket["detail"]["arguments"]["description"] == "<21 chars>"
    assert any(e["action"] == "tool.get_order_status" and e["outcome"] == "error" for e in entries)
    assert gateway.get("/audit", headers={"Authorization": f"Bearer {alice}"}).status_code == 403


def test_login_rejects_bad_password(gateway):
    assert gateway.post("/auth/login", json={"username": "alice", "password": "nope"}).status_code == 401
