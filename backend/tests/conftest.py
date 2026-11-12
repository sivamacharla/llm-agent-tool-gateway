import pytest
from fastapi.testclient import TestClient

from agent.config import AgentSettings
from agent.gateway_client import GatewayClient
from agent.graph import AgentRuntime
from agent.llm import RuleBasedLLM
from agent.main import create_app as create_agent_app
from gateway.config import GatewaySettings
from gateway.db import Database
from gateway.main import create_app as create_gateway_app

AGENT_SECRET = "test-agent-secret"
PASSWORDS = {"alice": "alice-demo", "bob": "bob-demo", "admin": "admin-demo"}


@pytest.fixture
def gw_settings() -> GatewaySettings:
    return GatewaySettings(
        database_path=":memory:", jwt_secret="test-signing-key-" + "x" * 32, agent_client_secret=AGENT_SECRET
    )


@pytest.fixture
def db() -> Database:
    return Database(":memory:")


@pytest.fixture
def gateway(gw_settings, db):
    with TestClient(create_gateway_app(gw_settings, db)) as client:
        yield client


def client_token(gateway, client_id: str = "support-agent", secret: str = AGENT_SECRET, scope: str | None = None):
    data = {"grant_type": "client_credentials", "client_id": client_id, "client_secret": secret}
    if scope:
        data["scope"] = scope
    response = gateway.post("/oauth/token", data=data)
    assert response.status_code == 200, response.text
    return response.json()["access_token"]


def user_token(gateway, username: str) -> str:
    response = gateway.post("/auth/login", json={"username": username, "password": PASSWORDS[username]})
    assert response.status_code == 200, response.text
    return response.json()["access_token"]


@pytest.fixture
def agent_token(gateway):
    return client_token(gateway)


@pytest.fixture
def alice(gateway):
    return user_token(gateway, "alice")


@pytest.fixture
def admin(gateway):
    return user_token(gateway, "admin")


@pytest.fixture
def agent_settings() -> AgentSettings:
    return AgentSettings(openai_api_key=None, client_secret=AGENT_SECRET, otel_exporter="none")


def make_runtime(agent_settings, gateway, llm=None) -> AgentRuntime:
    client = GatewayClient("http://testserver", "support-agent", AGENT_SECRET, http=gateway, retries=0)
    return AgentRuntime(agent_settings, llm or RuleBasedLLM(), client)


@pytest.fixture
def runtime(agent_settings, gateway):
    return make_runtime(agent_settings, gateway)


@pytest.fixture
def agent_api(agent_settings, runtime):
    with TestClient(create_agent_app(agent_settings, runtime)) as client:
        yield client


def run_turn(runtime: AgentRuntime, message: str, token: str, history=None):
    events = list(runtime.run(message, history or [], token))
    assert events[0]["type"] == "start" and events[-1]["type"] == "final"
    return events[-1], events[1:-1]
