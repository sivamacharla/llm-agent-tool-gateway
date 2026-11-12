from functools import lru_cache

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AgentSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="AGENT_", extra="ignore", populate_by_name=True)

    openai_api_key: str | None = Field(
        default=None, validation_alias=AliasChoices("OPENAI_API_KEY", "AGENT_OPENAI_API_KEY")
    )
    openai_model: str = "gpt-4o-mini"

    gateway_url: str = "http://127.0.0.1:8001"  # 127.0.0.1 avoids a ~2s IPv6 localhost lookup on Windows
    client_id: str = "support-agent"
    client_secret: str = "dev-agent-secret"
    gateway_timeout_seconds: float = 10.0

    max_tool_calls: int = 6
    max_write_calls: int = 1
    tool_result_max_chars: int = 4000

    otel_exporter: str = "none"  # none | console | otlp
    otel_endpoint: str | None = None  # e.g. http://jaeger:4318
    cors_origins: str = "http://localhost:5174,http://localhost:8081"

    @property
    def offline(self) -> bool:
        return not self.openai_api_key


@lru_cache
def get_agent_settings() -> AgentSettings:
    return AgentSettings()
