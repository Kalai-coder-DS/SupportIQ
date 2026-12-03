"""Minimal, provider-agnostic client for an optional AI (LLM) service.

Settings come from environment variables (see .env.example) and are read each time, so
nothing is hard-coded and the app works with no AI service at all.

    SUPPORTIQ_LLM_PROVIDER   anthropic | openai   (blank = AI suggestions off)
    SUPPORTIQ_LLM_API_KEY    the service's API key
    SUPPORTIQ_LLM_MODEL      model name (required for openai; anthropic has a default)
    SUPPORTIQ_LLM_BASE_URL   optional, for OpenAI-compatible services
    SUPPORTIQ_LLM_TIMEOUT_SECONDS   default 20

The API key is only ever placed in the request header. It is never logged, returned or
included in an error message.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import requests

PROVIDERS = ("anthropic", "openai")
DEFAULT_MODELS = {"anthropic": "claude-haiku-5-5"}
DEFAULT_BASE_URLS = {"anthropic": "https://api.anthropic.com", "openai": "https://api.openai.com"}
ANTHROPIC_VERSION = "2023-06-01"
MAX_OUTPUT_TOKENS = 600


class AIUnavailableError(Exception):
    """AI suggestions are switched off or not fully configured."""


class AIRequestError(Exception):
    """The AI service was called but did not return a usable answer."""


@dataclass(frozen=True)
class AISettings:
    provider: str
    api_key: str
    model: str
    base_url: str
    timeout: float

    def describe(self) -> str:
        """Safe, human-readable description (never includes the key)."""
        return f"{self.provider} · model {self.model}"


def load_settings(env: dict | None = None) -> AISettings:
    env = os.environ if env is None else env
    provider = (env.get("SUPPORTIQ_LLM_PROVIDER") or "").strip().lower()
    if not provider or provider == "none":
        raise AIUnavailableError("AI suggestions are switched off (no SUPPORTIQ_LLM_PROVIDER "
                                 "set in the .env file).")
    if provider not in PROVIDERS:
        raise AIUnavailableError(f"Unknown SUPPORTIQ_LLM_PROVIDER '{provider}'. Use "
                                 f"{' or '.join(PROVIDERS)}.")
    key = (env.get("SUPPORTIQ_LLM_API_KEY") or "").strip()
    if not key:
        raise AIUnavailableError("SUPPORTIQ_LLM_API_KEY is empty, so the AI service can't be "
                                 "used.")
    model = (env.get("SUPPORTIQ_LLM_MODEL") or "").strip() or DEFAULT_MODELS.get(provider, "")
    if not model:
        raise AIUnavailableError("Set SUPPORTIQ_LLM_MODEL to the model you want to use.")
    base = (env.get("SUPPORTIQ_LLM_BASE_URL") or "").strip().rstrip("/") \
        or DEFAULT_BASE_URLS[provider]
    if not base.startswith("https://") and not base.startswith("http://localhost"):
        raise AIUnavailableError("SUPPORTIQ_LLM_BASE_URL must start with https:// "
                                 "(or http://localhost for a local model).")
    try:
        timeout = float(env.get("SUPPORTIQ_LLM_TIMEOUT_SECONDS") or 20)
    except ValueError:
        timeout = 20.0
    return AISettings(provider, key, model, base, max(1.0, min(timeout, 120.0)))


def _friendly_http_error(status: int) -> str:
    if status in (401, 403):
        return "The AI service rejected the API key. Check SUPPORTIQ_LLM_API_KEY."
    if status == 404:
        return "The AI service did not recognise the model name. Check SUPPORTIQ_LLM_MODEL."
    if status == 429:
        return "The AI service is rate-limiting requests or the account is out of credit."
    if status >= 500:
        return "The AI service is having problems right now. Try again later."
    return f"The AI service returned an error (HTTP {status})."


def generate(system: str, user: str, settings: AISettings | None = None) -> str:
    """Send one request and return the text. Raises AIRequestError on any failure."""
    s = settings or load_settings()
    if s.provider == "anthropic":
        url = f"{s.base_url}/v1/messages"
        headers = {"x-api-key": s.api_key, "anthropic-version": ANTHROPIC_VERSION,
                   "content-type": "application/json"}
        body = {"model": s.model, "max_tokens": MAX_OUTPUT_TOKENS, "system": system,
                "messages": [{"role": "user", "content": user}]}
    else:
        url = f"{s.base_url}/v1/chat/completions"
        headers = {"Authorization": f"Bearer {s.api_key}", "Content-Type": "application/json"}
        body = {"model": s.model, "messages": [{"role": "system", "content": system},
                                               {"role": "user", "content": user}]}
    try:
        resp = requests.post(url, headers=headers, json=body, timeout=s.timeout)
    except requests.Timeout:
        raise AIRequestError(f"The AI service did not answer within {s.timeout:g} seconds.") \
            from None
    except requests.RequestException:
        raise AIRequestError("Could not reach the AI service. Check the internet connection.") \
            from None
    if resp.status_code != 200:
        raise AIRequestError(_friendly_http_error(resp.status_code))
    try:
        data = resp.json()
        if s.provider == "anthropic":
            text = "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
        else:
            text = data["choices"][0]["message"]["content"] or ""
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        raise AIRequestError("The AI service sent an answer in an unexpected format.") from None
    text = text.strip()
    if not text:
        raise AIRequestError("The AI service returned an empty answer.")
    return text
