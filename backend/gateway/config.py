from functools import lru_cache

from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict


class OAuthClient(BaseModel):
    client_id: str
    client_secret: str
    scopes: list[str]


class GatewaySettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="GATEWAY_", extra="ignore")

    jwt_secret: str = "change-me-dev-only-secret-at-least-32-bytes!!"
    jwt_issuer: str = "tool-gateway"
    jwt_audience: str = "tool-gateway"
    agent_token_ttl_seconds: int = 900
    user_token_ttl_seconds: int = 3600

    database_path: str = ":memory:"  # demo default; docker-compose sets a persistent file path
    agent_client_secret: str = "dev-agent-secret"
    cors_origins: str = "http://localhost:5174,http://localhost:8081"

    def clients(self) -> dict[str, OAuthClient]:
        """Registered OAuth2 clients. The agent gets only the scopes its tools need: it cannot approve refunds."""
        return {
            "support-agent": OAuthClient(
                client_id="support-agent",
                client_secret=self.agent_client_secret,
                scopes=["products:read", "orders:read", "tickets:write", "refunds:request"],
            ),
            "readonly-agent": OAuthClient(
                client_id="readonly-agent",
                client_secret=self.agent_client_secret + "-readonly",
                scopes=["products:read", "orders:read"],
            ),
        }


@lru_cache
def get_gateway_settings() -> GatewaySettings:
    return GatewaySettings()
