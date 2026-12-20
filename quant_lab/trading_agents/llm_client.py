"""
quant_lab/trading_agents/llm_client.py — Phase 2 Lightweight Multi-Backend BYOK LLM Client
==========================================================================================
Strictly adheres to Phase 2 lightweight & Module D1 open-source zero-leak security redlines:
1. ZERO heavy orchestration frameworks (NO langchain, langgraph, crewai); uses stdlib + `requests` ONLY.
2. Multi-backend support:
   - `offline`: Zero-key deterministic 4-Agent fallback (default for open-source visitors)
   - `gemini`: Google Gemini REST v1beta (with retired model migration & live /v1beta/models discovery)
   - `openai_compatible`: OpenAI / DeepSeek / OpenRouter `/chat/completions`
   - `ollama`: Local Ollama `/api/chat` (zero API key required)
3. 4 Inherited Security Redlines:
   - Session-isolated ONLY (`st.session_state`); ZERO `@st.cache_resource` / `@st.cache_data` or globals.
   - ZERO disk writes (`open()` / `.env` / JSON files strictly absent on credential path).
   - 100% error & `__repr__` redaction of Bearer tokens, `?key=`, `AIza...`, `sk-...`, headers.
   - Instant `wipe_llm_session_credentials()` memory purge.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, MutableMapping

import requests

# Session-state keys (strictly ephemeral RAM per browser session; NEVER cached or persisted to disk)
SESSION_KEY_LLM_PROVIDER = "qlab_phase2_llm_provider"
SESSION_KEY_LLM_API_KEY = "qlab_phase2_llm_api_key"
SESSION_KEY_LLM_BASE_URL = "qlab_phase2_llm_base_url"
SESSION_KEY_LLM_MODEL = "qlab_phase2_llm_model"

ALLOWED_LLM_PROVIDERS = ("offline", "gemini", "openai_compatible", "ollama")

DEFAULT_PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "offline": {
        "base_url": "",
        "model": "deterministic-grounded-v2",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "model": "gemini-2.5-flash",
    },
    "openai_compatible": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
    },
    "ollama": {
        "base_url": "http://localhost:11434",
        "model": "llama3.1",
    },
}

RETIRED_GEMINI_MAP: dict[str, str] = {
    "gemini-2.5-flash-lite": "gemini-3.5-flash-lite",
    "models/gemini-2.5-flash-lite": "gemini-3.5-flash-lite",
    "gemini-2.0-flash": "gemini-2.5-flash",
    "models/gemini-2.0-flash": "gemini-2.5-flash",
    "gemini-2.0-flash-lite": "gemini-3.5-flash-lite",
    "gemini-1.5-pro": "gemini-2.5-pro",
}

_LLM_REDACT_PATTERNS = [
    re.compile(r"(Authorization\s*[:=]\s*Bearer\s+)[^\s,;'\"]+", re.IGNORECASE),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]{6,}", re.IGNORECASE),
    re.compile(r"([?&]key=)[^&\s'\"<>]+", re.IGNORECASE),
    re.compile(r"(x-goog-api-key\s*[:=]\s*)[^\s,;'\"]+", re.IGNORECASE),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{12,}\b"),
    re.compile(r"\bsk-[0-9A-Za-z_\-]{12,}\b"),
    re.compile(r"((?:api_key|apikey|token|secret)\s*[:=]\s*['\"]?)[^\s,'\"&}]+", re.IGNORECASE),
]


def sanitize_llm_error(text: Any, extra_secrets: tuple[str, ...] = ()) -> str:
    """Scrub API keys, query-string keys, Bearer tokens, and auth headers from any error text."""
    s = str(text or "")
    for sec in extra_secrets:
        raw = str(sec or "").strip()
        if len(raw) >= 4:
            s = s.replace(raw, "[REDACTED]")
    for pat in _LLM_REDACT_PATTERNS:
        if pat.groups >= 1:
            s = pat.sub(r"\1[REDACTED]", s)
        else:
            s = pat.sub("[REDACTED_KEY]", s)
    return s


class LLMClientError(RuntimeError):
    """Sanitized base error for Phase 2 REST LLM calls."""

    def __init__(self, message: str, status_code: int | None = None, reason_code: str = "LLM_ERROR"):
        super().__init__(message)
        self.status_code = status_code
        self.reason_code = reason_code


class LLMAuthError(LLMClientError):
    """Raised on HTTP 401/403 or invalid API key."""


class LLMRateLimitError(LLMClientError):
    """Raised on HTTP 429 rate-limit / quota exhaustion."""


class LLMTransportError(LLMClientError):
    """Raised on timeout, connection refused, or HTTP 5xx."""


@dataclass
class LLMConfig:
    """Session-ephemeral LLM BYOK configuration. Overrides __repr__ to never leak api_key."""

    provider: str = "offline"
    api_key: str = ""
    base_url: str = ""
    model: str = ""
    temperature: float = 0.2
    timeout: float = 45.0

    def __post_init__(self) -> None:
        p = str(self.provider or "offline").strip().lower()
        if p not in ALLOWED_LLM_PROVIDERS:
            raise ValueError(f"Unsupported LLM provider '{p}'; expected one of {ALLOWED_LLM_PROVIDERS}.")
        self.provider = p
        preset = DEFAULT_PROVIDER_PRESETS[p]
        if not self.base_url:
            self.base_url = preset["base_url"]
        self.base_url = self.base_url.rstrip("/")
        if not self.model:
            self.model = preset["model"]
        self.api_key = str(self.api_key or "").strip()

    @property
    def is_live_enabled(self) -> bool:
        if self.provider == "offline":
            return False
        if self.provider == "ollama":
            return bool(self.base_url)
        return bool(self.api_key)

    def secret_values(self) -> tuple[str, ...]:
        return (self.api_key,) if self.api_key else ()

    def wipe(self) -> None:
        self.api_key = ""

    def __repr__(self) -> str:
        return (
            f"LLMConfig(provider={self.provider!r}, model={self.model!r}, "
            f"base_url={self.base_url!r}, api_key='[REDACTED]')"
        )

    __str__ = __repr__


def _resolve_session(session_state: MutableMapping[str, Any] | None = None) -> MutableMapping[str, Any]:
    if session_state is not None:
        return session_state
    try:
        import streamlit as st
        return st.session_state
    except Exception:
        return {}


def save_llm_session_config(
    config: LLMConfig,
    session_state: MutableMapping[str, Any] | None = None,
) -> LLMConfig:
    """Store LLM BYOK configuration exclusively in the current visitor's `st.session_state` (RAM-only)."""
    sess = _resolve_session(session_state)
    sess[SESSION_KEY_LLM_PROVIDER] = config.provider
    sess[SESSION_KEY_LLM_API_KEY] = config.api_key
    sess[SESSION_KEY_LLM_BASE_URL] = config.base_url
    sess[SESSION_KEY_LLM_MODEL] = config.model
    return config


def load_llm_session_config(
    session_state: MutableMapping[str, Any] | None = None,
) -> LLMConfig:
    """Load current visitor's ephemeral LLM configuration; defaults to zero-key `offline` mode."""
    sess = _resolve_session(session_state)
    provider = str(sess.get(SESSION_KEY_LLM_PROVIDER) or "offline")
    if provider not in ALLOWED_LLM_PROVIDERS:
        provider = "offline"
    return LLMConfig(
        provider=provider,
        api_key=str(sess.get(SESSION_KEY_LLM_API_KEY) or ""),
        base_url=str(sess.get(SESSION_KEY_LLM_BASE_URL) or ""),
        model=str(sess.get(SESSION_KEY_LLM_MODEL) or ""),
    )


def wipe_llm_session_credentials(
    session_state: MutableMapping[str, Any] | None = None,
) -> None:
    """Immediately destroy all in-memory LLM credentials from the visitor's session."""
    sess = _resolve_session(session_state)
    for k in (
        SESSION_KEY_LLM_PROVIDER,
        SESSION_KEY_LLM_API_KEY,
        SESSION_KEY_LLM_BASE_URL,
        SESSION_KEY_LLM_MODEL,
        "user_gemini_key",
    ):
        sess.pop(k, None)


def _gemini_model_candidates(requested: str) -> list[str]:
    clean = str(requested or "gemini-2.5-flash").strip().replace("models/", "")
    primary = RETIRED_GEMINI_MAP.get(clean, clean)
    cands = [
        primary,
        "gemini-2.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-2.5-pro",
    ]
    return list(dict.fromkeys(cands))


class LightweightRESTLLMClient:
    """Pure `requests`-only multi-backend REST client with zero external LLM framework bloat."""

    def __init__(self, config: LLMConfig, http_session: Any | None = None) -> None:
        self._config = config
        self._http = http_session if http_session is not None else requests.Session()

    @property
    def config(self) -> LLMConfig:
        return self._config

    def __repr__(self) -> str:
        return f"LightweightRESTLLMClient(config={self._config!r})"

    __str__ = __repr__

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        if self._config.provider == "offline":
            raise LLMClientError("Offline mode selected; use deterministic generator.", reason_code="OFFLINE_MODE")
        if self._config.provider == "gemini":
            return self._call_gemini(system_prompt, user_prompt)
        if self._config.provider == "openai_compatible":
            return self._call_openai_compatible(system_prompt, user_prompt)
        if self._config.provider == "ollama":
            return self._call_ollama(system_prompt, user_prompt)
        raise LLMClientError(f"Unsupported provider: {self._config.provider}", reason_code="UNSUPPORTED_PROVIDER")

    def _raise_for_status(self, resp: Any, provider_label: str) -> None:
        code = int(getattr(resp, "status_code", 0) or 0)
        if code == 200:
            return
        body = sanitize_llm_error(getattr(resp, "text", "")[:320], self._config.secret_values())
        if code in (401, 403):
            raise LLMAuthError(f"{provider_label} authentication failed (HTTP {code}): {body}", status_code=code, reason_code="AUTH_FAILED")
        if code == 429:
            raise LLMRateLimitError(f"{provider_label} rate limit / quota hit (HTTP 429): {body}", status_code=429, reason_code="RATE_LIMITED")
        if code == 400 and ("API_KEY_INVALID" in body or "invalid api key" in body.lower()):
            raise LLMAuthError(f"{provider_label} invalid API key (HTTP 400): {body}", status_code=400, reason_code="INVALID_API_KEY")
        raise LLMTransportError(f"{provider_label} HTTP {code}: {body}", status_code=code, reason_code="HTTP_ERROR")

    def _call_gemini(self, system_prompt: str, user_prompt: str) -> str:
        if not self._config.api_key:
            raise LLMAuthError("Missing Gemini API key.", status_code=401, reason_code="MISSING_KEY")
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": self._config.temperature},
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._config.api_key,
        }
        candidates = _gemini_model_candidates(self._config.model)
        last_exc: Exception | None = None

        for model_id in candidates:
            url = f"{self._config.base_url}/models/{model_id}:generateContent"
            try:
                resp = self._http.post(url, headers=headers, json=payload, timeout=self._config.timeout)
            except Exception as exc:
                last_exc = LLMTransportError(
                    f"Gemini network error: {sanitize_llm_error(exc, self._config.secret_values())}",
                    reason_code="NETWORK_ERROR",
                )
                continue

            code = int(getattr(resp, "status_code", 0) or 0)
            if code == 200:
                data = resp.json() or {}
                cands = data.get("candidates") or []
                if cands:
                    parts = (cands[0].get("content") or {}).get("parts") or []
                    txt = "".join(str(p.get("text") or "") for p in parts)
                    if txt.strip():
                        return txt.strip()
                last_exc = LLMTransportError("Gemini returned empty response body.", status_code=200, reason_code="EMPTY_BODY")
                continue

            if code == 404:
                last_exc = LLMTransportError(f"Gemini model '{model_id}' returned HTTP 404.", status_code=404, reason_code="MODEL_NOT_FOUND")
                continue
            self._raise_for_status(resp, "Gemini")

        # Live model discovery fallback when all static candidates returned 404
        http_get = getattr(self._http, "get", None)
        if callable(http_get) and isinstance(last_exc, LLMTransportError) and last_exc.status_code == 404:
            try:
                r_list = http_get(f"{self._config.base_url}/models", headers=headers, timeout=15)
                if int(getattr(r_list, "status_code", 0) or 0) == 200:
                    models_data = (r_list.json() or {}).get("models") or []
                    for m_obj in models_data:
                        m_id = str(m_obj.get("name", "")).replace("models/", "")
                        methods = m_obj.get("supportedGenerationMethods") or []
                        if (
                            "generateContent" in methods
                            and "gemini" in m_id.lower()
                            and not any(skip in m_id.lower() for skip in ("tts", "image", "embedding", "aqa", "vision", "audio"))
                            and m_id not in candidates
                        ):
                            r_d = self._http.post(
                                f"{self._config.base_url}/models/{m_id}:generateContent",
                                headers=headers,
                                json=payload,
                                timeout=self._config.timeout,
                            )
                            if int(getattr(r_d, "status_code", 0) or 0) == 200:
                                cands = (r_d.json() or {}).get("candidates") or []
                                if cands:
                                    parts = (cands[0].get("content") or {}).get("parts") or []
                                    txt = "".join(str(p.get("text") or "") for p in parts)
                                    if txt.strip():
                                        return txt.strip()
            except Exception:
                pass

        if isinstance(last_exc, LLMClientError):
            raise last_exc
        raise LLMTransportError("All Gemini candidate models failed.", reason_code="ALL_CANDIDATES_FAILED")

    def _call_openai_compatible(self, system_prompt: str, user_prompt: str) -> str:
        if not self._config.api_key:
            raise LLMAuthError("Missing OpenAI-compatible API key.", status_code=401, reason_code="MISSING_KEY")
        url = f"{self._config.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._config.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self._config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self._config.temperature,
        }
        try:
            resp = self._http.post(url, headers=headers, json=payload, timeout=self._config.timeout)
        except Exception as exc:
            raise LLMTransportError(
                f"OpenAI-compatible network error: {sanitize_llm_error(exc, self._config.secret_values())}",
                reason_code="NETWORK_ERROR",
            ) from None

        self._raise_for_status(resp, "OpenAI-Compatible")
        data = resp.json() or {}
        choices = data.get("choices") or []
        if choices:
            content = str(((choices[0].get("message") or {}).get("content")) or "").strip()
            if content:
                return content
        raise LLMTransportError("OpenAI-compatible endpoint returned empty message content.", status_code=200, reason_code="EMPTY_BODY")

    def _call_ollama(self, system_prompt: str, user_prompt: str) -> str:
        url = f"{self._config.base_url}/api/chat"
        payload = {
            "model": self._config.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {"temperature": self._config.temperature},
        }
        try:
            resp = self._http.post(url, json=payload, timeout=self._config.timeout)
        except Exception as exc:
            raise LLMTransportError(
                f"Local Ollama network error: {sanitize_llm_error(exc, self._config.secret_values())}",
                reason_code="NETWORK_ERROR",
            ) from None

        self._raise_for_status(resp, "Ollama")
        data = resp.json() or {}
        msg = data.get("message") or {}
        content = str(msg.get("content") or data.get("response") or "").strip()
        if content:
            return content
        raise LLMTransportError("Local Ollama returned empty message content.", status_code=200, reason_code="EMPTY_BODY")
