"""JWT issuing/verification, scope checks, and password hashing."""

from __future__ import annotations

import hashlib
import hmac
import os
import time
import uuid
from dataclasses import dataclass

import jwt
from fastapi import HTTPException, status

from .config import GatewaySettings

ALGORITHM = "HS256"


@dataclass(frozen=True)
class Principal:
    subject: str
    kind: str  # "client" (an OAuth2 client such as the agent) or "user" (an end user)
    scopes: frozenset[str]
    role: str | None = None
    customer_id: str | None = None


def issue_token(
    settings: GatewaySettings,
    *,
    subject: str,
    kind: str,
    scopes: list[str],
    ttl: int,
    role: str | None = None,
    customer_id: str | None = None,
) -> str:
    now = int(time.time())
    claims = {
        "iss": settings.jwt_issuer,
        "aud": settings.jwt_audience,
        "sub": subject,
        "kind": kind,
        "scope": " ".join(sorted(scopes)),
        "iat": now,
        "nbf": now,
        "exp": now + ttl,
        "jti": uuid.uuid4().hex,
    }
    if role:
        claims["role"] = role
    if customer_id:
        claims["customer_id"] = customer_id
    return jwt.encode(claims, settings.jwt_secret, algorithm=ALGORITHM)


def verify_token(settings: GatewaySettings, token: str | None, *, expected_kind: str) -> Principal:
    if not token:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, "Missing bearer token", headers={"WWW-Authenticate": "Bearer"}
        )
    try:
        claims = jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[ALGORITHM],  # pinned: never accept "none" or a different algorithm from the token header
            audience=settings.jwt_audience,
            issuer=settings.jwt_issuer,
            options={"require": ["exp", "iat", "sub", "aud", "iss"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, "Token expired", headers={"WWW-Authenticate": "Bearer"}
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, f"Invalid token: {type(exc).__name__}", headers={"WWW-Authenticate": "Bearer"}
        ) from exc
    if claims.get("kind") != expected_kind:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, f"Expected a {expected_kind} token")
    return Principal(
        subject=claims["sub"],
        kind=claims["kind"],
        scopes=frozenset(claims.get("scope", "").split()),
        role=claims.get("role"),
        customer_id=claims.get("customer_id"),
    )


def require_scope(principal: Principal, scope: str) -> None:
    if scope not in principal.scopes:
        raise HTTPException(status.HTTP_403_FORBIDDEN, f"Missing required scope '{scope}'")


def bearer(authorization: str | None) -> str | None:
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return None


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000)
    return f"{salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    salt_hex, digest_hex = stored.split("$", 1)
    candidate = hash_password(password, bytes.fromhex(salt_hex)).split("$", 1)[1]
    return hmac.compare_digest(candidate, digest_hex)


def mask_email(email: str) -> str:
    name, _, domain = email.partition("@")
    return f"{name[:1]}***@{domain}" if domain else "***"
