"""HTTP client for the Tool Gateway: client-credentials token caching, catalog, and resilient tool invocation."""

from __future__ import annotations

import threading
import time

import httpx

RETRYABLE_STATUS = {502, 503, 504}


class GatewayError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _detail(response: httpx.Response):
    try:
        return response.json().get("detail", response.text)
    except ValueError:
        return response.text


class GatewayClient:
    def __init__(
        self,
        base_url: str,
        client_id: str,
        client_secret: str,
        *,
        http: httpx.Client | None = None,
        timeout: float = 10.0,
        retries: int = 2,
    ):
        self.http = http or httpx.Client(base_url=base_url, timeout=timeout)
        self.client_id = client_id
        self.client_secret = client_secret
        self.retries = retries
        self._token: str | None = None
        self._expires_at = 0.0
        self._lock = threading.Lock()

    def _agent_token(self, force: bool = False) -> str:
        with self._lock:
            if not force and self._token and time.time() < self._expires_at - 30:
                return self._token
            response = self.http.post(
                "/oauth/token",
                data={
                    "grant_type": "client_credentials",
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                },
            )
            if response.status_code != 200:
                raise GatewayError(response.status_code, f"Token request failed: {_detail(response)}")
            body = response.json()
            self._token, self._expires_at = body["access_token"], time.time() + body["expires_in"]
            return self._token

    def catalog(self) -> list[dict]:
        response = self.http.get("/tools", headers={"Authorization": f"Bearer {self._agent_token()}"})
        if response.status_code != 200:
            raise GatewayError(response.status_code, f"Catalog request failed: {_detail(response)}")
        return response.json()["tools"]

    def login(self, username: str, password: str) -> dict:
        response = self.http.post("/auth/login", json={"username": username, "password": password})
        if response.status_code != 200:
            raise GatewayError(response.status_code, str(_detail(response)))
        return response.json()

    def invoke(
        self, name: str, arguments: dict, *, user_token: str, correlation_id: str, idempotency_key: str | None = None
    ) -> dict:
        """Invoke a tool. Never raises for tool-level failures: errors come back as data the LLM can explain.

        Retries transport errors and 502/503/504 with exponential backoff. That is safe for reads, and for
        writes because every write carries an idempotency key the gateway de-duplicates on.
        """
        headers = {"X-User-Token": user_token, "X-Correlation-ID": correlation_id}
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        refreshed = False
        attempt = 0
        while True:
            try:
                headers["Authorization"] = f"Bearer {self._agent_token()}"
                response = self.http.post(f"/tools/{name}/invoke", json={"arguments": arguments}, headers=headers)
            except httpx.HTTPError as exc:
                if attempt < self.retries:
                    attempt += 1
                    time.sleep(0.2 * 2**attempt)
                    continue
                return {
                    "tool": name,
                    "ok": False,
                    "status": 503,
                    "error": f"Gateway unavailable ({type(exc).__name__})",
                }
            except GatewayError as exc:
                return {"tool": name, "ok": False, "status": exc.status, "error": str(exc)}

            if response.status_code == 401 and not refreshed and "expired" in str(_detail(response)).lower():
                self._agent_token(force=True)
                refreshed = True
                continue
            if response.status_code in RETRYABLE_STATUS and attempt < self.retries:
                attempt += 1
                time.sleep(0.2 * 2**attempt)
                continue
            if response.is_success:
                return {**response.json(), "status": response.status_code}
            return {"tool": name, "ok": False, "status": response.status_code, "error": _detail(response)}
