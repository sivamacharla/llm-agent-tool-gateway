"""Tool Gateway API: OAuth2 client-credentials tokens, user login, tool catalog and invocation, approvals, audit."""

from __future__ import annotations

import hmac
import json
import logging
import time

from fastapi import Body, FastAPI, Form, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from jsonschema import Draft202012Validator
from pydantic import BaseModel, Field

from .config import GatewaySettings, get_gateway_settings
from .db import Database
from .security import (
    Principal,
    bearer,
    issue_token,
    mask_email,
    require_scope,
    verify_password,
    verify_token,
)
from .tools import TOOLS, ToolError

log = logging.getLogger("gateway")

ROLE_SCOPES = {
    "customer": ["customer"],
    "admin": ["approvals:read", "approvals:write", "audit:read"],
}
SENSITIVE_KEYS = {"description", "reason"}


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class Decision(BaseModel):
    approve: bool
    note: str | None = Field(default=None, max_length=500)


def _mask_args(args: dict) -> dict:
    """Keep audit logs useful without storing free-text customer content verbatim."""
    return {k: (f"<{len(str(v))} chars>" if k in SENSITIVE_KEYS else v) for k, v in args.items()}


def create_app(settings: GatewaySettings | None = None, db: Database | None = None) -> FastAPI:
    settings = settings or get_gateway_settings()
    db = db or Database(settings.database_path)
    validators = {name: Draft202012Validator(tool.input_schema) for name, tool in TOOLS.items()}

    app = FastAPI(title="Tool Gateway", version="1.0.0")
    app.state.db = db
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def client_principal(authorization: str | None) -> Principal:
        return verify_token(settings, bearer(authorization), expected_kind="client")

    def user_principal(token: str | None) -> Principal:
        return verify_token(settings, token, expected_kind="user")

    @app.get("/health")
    def health():
        return {"status": "ok", "tools": len(TOOLS)}

    @app.post("/oauth/token")
    def token(
        grant_type: str = Form(...),
        client_id: str = Form(...),
        client_secret: str = Form(...),
        scope: str | None = Form(default=None),
    ):
        if grant_type != "client_credentials":
            raise HTTPException(400, {"error": "unsupported_grant_type"})
        client = settings.clients().get(client_id)
        if not client or not hmac.compare_digest(client.client_secret.encode(), client_secret.encode()):
            db.audit(actor=client_id, action="oauth.token", outcome="denied", detail={"reason": "invalid_client"})
            raise HTTPException(401, {"error": "invalid_client"})
        requested = set(scope.split()) if scope else set(client.scopes)
        if not requested <= set(client.scopes):
            raise HTTPException(400, {"error": "invalid_scope", "allowed": sorted(client.scopes)})
        access_token = issue_token(
            settings, subject=client_id, kind="client", scopes=sorted(requested), ttl=settings.agent_token_ttl_seconds
        )
        db.audit(actor=client_id, action="oauth.token", outcome="allowed", detail={"scope": sorted(requested)})
        return {
            "access_token": access_token,
            "token_type": "bearer",
            "expires_in": settings.agent_token_ttl_seconds,
            "scope": " ".join(sorted(requested)),
        }

    @app.post("/auth/login")
    def login(body: LoginRequest):
        user = db.one("SELECT * FROM users WHERE username = ?", (body.username,))
        if not user or not verify_password(body.password, user["password_hash"]):
            db.audit(actor=body.username, action="auth.login", outcome="denied")
            raise HTTPException(401, "Invalid username or password")
        customer = (
            db.one("SELECT name, email FROM customers WHERE customer_id = ?", (user["customer_id"],))
            if user["customer_id"]
            else None
        )
        access_token = issue_token(
            settings,
            subject=user["username"],
            kind="user",
            scopes=ROLE_SCOPES[user["role"]],
            ttl=settings.user_token_ttl_seconds,
            role=user["role"],
            customer_id=user["customer_id"],
        )
        db.audit(actor=user["username"], action="auth.login", outcome="allowed")
        return {
            "access_token": access_token,
            "token_type": "bearer",
            "expires_in": settings.user_token_ttl_seconds,
            "user": {
                "username": user["username"],
                "role": user["role"],
                "customer_id": user["customer_id"],
                "name": customer["name"] if customer else "Administrator",
                "email": mask_email(customer["email"]) if customer else None,
            },
        }

    @app.get("/tools")
    def list_tools(authorization: str | None = Header(default=None)):
        client = client_principal(authorization)
        # Each client only sees the tools its scopes allow it to call.
        return {"tools": [t.public() for t in TOOLS.values() if t.scope in client.scopes]}

    @app.post("/tools/{name}/invoke")
    def invoke(
        name: str,
        body: dict = Body(...),
        authorization: str | None = Header(default=None),
        x_user_token: str | None = Header(default=None),
        x_correlation_id: str | None = Header(default=None),
        idempotency_key: str | None = Header(default=None),
    ):
        client = client_principal(authorization)
        audit = {"actor": client.subject, "correlation_id": x_correlation_id, "action": f"tool.{name}"}
        tool = TOOLS.get(name)
        if tool is None:
            db.audit(**audit, outcome="denied", detail={"reason": "unknown_tool"})
            raise HTTPException(404, f"Unknown tool '{name}'")
        try:
            require_scope(client, tool.scope)
            user = user_principal(x_user_token)
            if user.role != "customer" or not user.customer_id:
                raise HTTPException(403, "Tools act on behalf of a signed-in customer")
        except HTTPException as exc:
            db.audit(**audit, outcome="denied", detail={"reason": exc.detail})
            raise
        audit["on_behalf_of"] = user.customer_id

        args = body.get("arguments", {})
        errors = (
            [e.message for e in sorted(validators[name].iter_errors(args), key=str)]
            if isinstance(args, dict)
            else ["arguments must be an object"]
        )
        if errors:
            db.audit(**audit, outcome="rejected", detail={"reason": "invalid_arguments", "errors": errors[:5]})
            raise HTTPException(422, {"error": "invalid_arguments", "details": errors[:5]})

        idem_key = f"{client.subject}:{idempotency_key}" if tool.side_effect == "write" and idempotency_key else None
        if idem_key:
            cached = db.one("SELECT response FROM idempotency WHERE key = ?", (idem_key,))
            if cached:
                return {**json.loads(cached["response"]), "idempotent_replay": True}

        try:
            result = tool.handler(db, user, args)
        except ToolError as exc:
            db.audit(
                **audit,
                outcome="error",
                detail={"status": exc.status, "error": exc.message, "arguments": _mask_args(args)},
            )
            raise HTTPException(exc.status, exc.message) from exc

        response = {"tool": name, "ok": True, "result": result, "requires_approval": tool.requires_approval}
        if idem_key:
            with db.tx() as c:
                c.execute(
                    "INSERT OR IGNORE INTO idempotency VALUES (?, ?, ?, ?)",
                    (idem_key, name, json.dumps(response), time.time()),
                )
        db.audit(**audit, outcome="allowed", detail={"arguments": _mask_args(args)})
        return response

    def admin(authorization: str | None, scope: str) -> Principal:
        principal = user_principal(bearer(authorization))
        require_scope(principal, scope)
        return principal

    @app.get("/approvals")
    def approvals(authorization: str | None = Header(default=None)):
        admin(authorization, "approvals:read")
        rows = db.query(
            "SELECT r.*, c.name AS customer_name FROM refund_requests r JOIN customers c USING (customer_id) "
            "ORDER BY (r.status = 'pending_approval') DESC, r.created_at DESC LIMIT 50"
        )
        return {"approvals": rows}

    @app.post("/approvals/{refund_id}/decision")
    def decide(refund_id: str, body: Decision, authorization: str | None = Header(default=None)):
        reviewer = admin(authorization, "approvals:write")
        status = "approved" if body.approve else "rejected"
        with db.tx() as c:
            updated = c.execute(
                "UPDATE refund_requests SET status = ?, decided_by = ?, decision_note = ? "
                "WHERE refund_id = ? AND status = 'pending_approval'",
                (status, reviewer.subject, body.note, refund_id),
            ).rowcount
        if not updated:
            exists = db.one("SELECT status FROM refund_requests WHERE refund_id = ?", (refund_id,))
            raise HTTPException(409 if exists else 404, "Already decided" if exists else "Refund request not found")
        db.audit(actor=reviewer.subject, action="refund.decision", outcome=status, detail={"refund_id": refund_id})
        return {"refund_id": refund_id, "status": status}

    @app.get("/audit")
    def audit_log(authorization: str | None = Header(default=None), limit: int = Query(default=50, ge=1, le=500)):
        admin(authorization, "audit:read")
        rows = db.query("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,))
        return {"entries": [{**r, "detail": json.loads(r["detail"] or "{}")} for r in rows]}

    return app
