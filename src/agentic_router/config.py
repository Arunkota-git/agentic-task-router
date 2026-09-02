from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AGENT_", env_file=".env", extra="ignore")

    planner: str = "rules"

    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    request_timeout_s: float = 20.0

    # Budgets. Every one of these is a hard stop, not a warning: an agent
    # without a ceiling is an unbounded bill and an unbounded blast radius.
    max_steps: int = 8
    max_tool_calls: int = 6
    max_cost_cents: float = 25.0
    tool_timeout_s: float = 5.0

    refund_auto_approve_limit_pence: int = 5000


def get_settings() -> Settings:
    return Settings()
