import logging
import os

logger = logging.getLogger("utils.llm_factory")


def _get_settings():
    # Lazy import to avoid circular issues
    from config import get_settings
    return get_settings()


def create_llm(temperature: float = 0.2):
    settings = _get_settings()
    provider = settings.llm_provider.lower()

    if provider == "groq" and settings.groq_api_key:
        return _groq(temperature, settings)
    elif provider == "openai" and settings.openai_api_key:
        return _openai(temperature, settings)
    elif settings.groq_api_key:
        return _groq(temperature, settings)
    elif settings.openai_api_key:
        return _openai(temperature, settings)
    else:
        raise ValueError(
            "No API key found!\n"
            "Set GROQ_API_KEY in your .env file.\n"
            "Get a FREE key at: https://console.groq.com"
        )


def _groq(temperature, settings):
    from langchain_groq import ChatGroq
    llm = ChatGroq(
        api_key=settings.groq_api_key,
        model_name=settings.groq_model,
        temperature=temperature,
        max_tokens=1024,
    )
    logger.info(f"LLM ready: Groq / {settings.groq_model}")
    return llm


def _openai(temperature, settings):
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(
        api_key=settings.openai_api_key,
        model=settings.openai_model,
        temperature=temperature,
    )
    logger.info(f"LLM ready: OpenAI / {settings.openai_model}")
    return llm


def get_provider_info() -> dict:
    settings = _get_settings()
    if settings.llm_provider == "groq" and settings.groq_api_key:
        return {"provider": "groq", "model": settings.groq_model}
    elif settings.openai_api_key:
        return {"provider": "openai", "model": settings.openai_model}
    return {"provider": "none", "model": "none"}
