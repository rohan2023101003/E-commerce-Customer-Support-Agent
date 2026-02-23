import os
from functools import lru_cache
from typing import List, Literal
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        # Look for .env in the same directory as this file (backend/)
        env_file=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    llm_provider:   Literal["groq", "openai"] = "groq"

    groq_api_key:   str   = ""
    groq_model:     str   = "llama3-70b-8192"

    openai_api_key: str   = ""
    openai_model:   str   = "gpt-3.5-turbo"

    app_host:       str   = "0.0.0.0"
    app_port:       int   = 8000
    app_debug:      bool  = True

    escalation_confidence_threshold: float = 0.4
    max_conversation_turns:          int   = 5

    log_level:      str   = "INFO"


@lru_cache()
def get_settings() -> Settings:
    return Settings()
