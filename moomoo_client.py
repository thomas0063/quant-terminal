"""
quant_lab/moomoo_client.py — Module D1: Moomoo OpenAPI Cloud REST Client (Physical Read-Only)
=============================================================================================
Open-Source Zero-Leak Security Architecture:
1. Physical Read-Only Scope (`quote:read`): Contains ZERO order placement, modification, or
   cancellation endpoints anywhere in this module.
2. No OpenD required: Supports Moomoo Cloud REST API via two authentication schemes:
   - OAuth 2.1 short-lived Access Token (recommended for public Streamlit Cloud deployments)
   - AppKey + Ed25519 / RSA-SHA256 private key signature (optional for local personal use)
3. Strict Credential Sanitization: Every exception, log message, and __repr__ automatically
   redacts Authorization headers, Bearer tokens, AppKeys, signatures, and PEM private keys.
4. Session-Ephemeral Only: Never writes credentials to disk, environment files, or caches.
"""

from __future__ import annotations

import base64
import hashlib
import re
import secrets
import time
from dataclasses import dataclass
from typing import Any

import requests

ALLOWED_SCOPE = "quote:read"
DEFAULT_MOOMOO_BASE_URL = "https://openapi.moomoo.com"

# Strictly read-only quotation & research endpoints (ZERO trading endpoints permitted)
READONLY_ENDPOINTS: dict[str, str] = {
    "permissions": "/api/v1.0/quote/permissions",
    "history_quota": "/api/v1.0/quote/quotas/history-kline",
    "snapshot": "/api/v1.0/quote/snapshot",
    "history_kline": "/api/v1.0/quote/history-kline",
    "fundamentals": "/api/v1.0/quote/fundamentals",
    "option_chain": "/api/v1.0/quote/option-chain",
}

_REDACT_PATTERNS = [
    re.compile(r"(Authorization\s*[:=]\s*Bearer\s+)[^\s,;'\"]+", re.IGNORECASE),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]{6,}", re.IGNORECASE),
    re.compile(r"(X-MM-(?:Signature|AppKey)\s*[:=]\s*)[^\s,;'\"]+", re.IGNORECASE),
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----", re.IGNORECASE),
    re.compile(r"((?:access_token|token|app_key|private_key|secret|signature)\s*[:=]\s*['\"]?)[^\s,'\"&}]+", re.IGNORECASE),
]


def sanitize_sensitive_text(text: Any, extra_secrets: list[str] | tuple[str, ...] = ()) -> str:
    """Scrub Authorization headers, tokens, signatures, and PEM keys from any error string."""
    s = str(text or "")
    for secret_val in extra_secrets:
        if not secret_val:
            continue
        raw = str(secret_val).strip()
        if len(raw) >= 4:
            s = s.replace(raw, "[REDACTED]")
        # Also scrub individual lines of multi-line PEM private keys
        if "\n" in raw:
            for line in raw.splitlines():
                ln = line.strip()
                if len(ln) >= 12 and not ln.startswith("-----"):
                    s = s.replace(ln, "[REDACTED]")

    for pat in _REDACT_PATTERNS:
        if pat.groups >= 1:
            s = pat.sub(r"\1[REDACTED]", s)
        else:
            s = pat.sub("[REDACTED_PRIVATE_KEY]", s)
    return s


class MoomooAPIError(RuntimeError):
    """Base sanitized exception raised when Moomoo Cloud REST fails and triggers yfinance fallback."""

    def __init__(self, message: str, status_code: int | None = None, reason_code: str = "API_ERROR"):
        super().__init__(message)
        self.status_code = status_code
        self.reason_code = reason_code


class MoomooAuthError(MoomooAPIError):
    """Raised on HTTP 401/403 or invalid/expired read-only token/signature."""


class MoomooQuotaError(MoomooAPIError):
    """Raised on HTTP 429 or exhausted history-kline quota."""


class MoomooPermissionError(MoomooAPIError):
    """Raised when the user's Moomoo account lacks API quote permission for a requested market."""


def to_moomoo_symbol(yahoo_symbol: str) -> str:
    """Convert Yahoo Finance ticker (e.g. NVDA, 1155.KL) to Moomoo market-prefixed code."""
    sym = str(yahoo_symbol or "").strip().upper()
    if sym.startswith(("US.", "MY.", "HK.", "SG.")):
        return sym
    if sym.endswith(".KL"):
        return f"MY.{sym[:-3]}"
    if sym.endswith(".HK"):
        return f"HK.{sym[:-3].zfill(5)}"
    if sym.endswith(".SI"):
        return f"SG.{sym[:-3]}"
    return f"US.{sym}"


@dataclass
class MoomooCredentials:
    """
    In-memory session-ephemeral read-only credentials container.
    Overrides __repr__ / __str__ to guarantee zero credential exposure in logs or tracebacks.
    """

    auth_mode: str = "oauth_token"  # "oauth_token" | "app_key_signature"
    access_token: str = ""
    app_key: str = ""
    private_key_pem: str = ""
    base_url: str = DEFAULT_MOOMOO_BASE_URL
    scope: str = ALLOWED_SCOPE

    def __post_init__(self) -> None:
        if self.auth_mode not in ("oauth_token", "app_key_signature"):
            raise ValueError("Unsupported auth_mode; must be 'oauth_token' or 'app_key_signature'.")
        # Physical read-only enforcement: never allow any scope other than quote:read
        if str(self.scope).strip().lower() != ALLOWED_SCOPE:
            raise ValueError(f"Physical read-only violation: only scope='{ALLOWED_SCOPE}' is allowed.")
        self.scope = ALLOWED_SCOPE
        self.base_url = (self.base_url or DEFAULT_MOOMOO_BASE_URL).rstrip("/")

    def secret_values(self) -> tuple[str, ...]:
        return tuple(v for v in (self.access_token, self.app_key, self.private_key_pem) if v)

    def wipe(self) -> None:
        self.access_token = ""
        self.app_key = ""
        self.private_key_pem = ""

    def __repr__(self) -> str:
        return (
            f"MoomooCredentials(auth_mode={self.auth_mode!r}, scope={self.scope!r}, "
            f"base_url={self.base_url!r}, credentials='[REDACTED]')"
        )

    __str__ = __repr__


def build_canonical_signing_payload(
    method: str,
    path: str,
    timestamp: str,
    nonce: str,
    body_bytes: bytes = b"",
) -> bytes:
    """Construct canonical Cloud REST signing string: METHOD\\nPATH\\nTIMESTAMP\\nNONCE\\nSHA256(BODY)."""
    body_hash = hashlib.sha256(body_bytes or b"").hexdigest()
    canonical = f"{method.upper()}\n{path}\n{timestamp}\n{nonce}\n{body_hash}"
    return canonical.encode("utf-8")


def has_cryptography_support() -> bool:
    """Return True if optional `cryptography` package is available for Ed25519 / RSA-SHA256 signing."""
    try:
        from cryptography.hazmat.primitives import hashes, serialization  # noqa: F401
        from cryptography.hazmat.primitives.asymmetric import ed25519, padding, rsa  # noqa: F401
        return True
    except Exception:
        return False


def sign_request_payload(private_key_pem: str, payload: bytes) -> tuple[str, str]:
    """
    Sign canonical request payload using either an Ed25519 or RSA private key PEM.
    Returns (signature_b64, algorithm_name).
    Degrades cleanly with a clear MoomooAuthError if `cryptography` is absent.
    """
    try:
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ed25519, padding, rsa
    except ImportError:
        raise MoomooAuthError(
            "Private key signature mode requires the optional `cryptography` package (`pip install cryptography>=42.0`). "
            "Switch to OAuth 2.1 Access Token mode, which works with zero cryptography dependency.",
            status_code=400,
            reason_code="CRYPTOGRAPHY_UNAVAILABLE",
        ) from None

    pem_bytes = private_key_pem.strip().encode("utf-8")
    key = serialization.load_pem_private_key(pem_bytes, password=None)

    if isinstance(key, ed25519.Ed25519PrivateKey):
        sig = key.sign(payload)
        return base64.b64encode(sig).decode("ascii"), "ED25519"
    if isinstance(key, rsa.RSAPrivateKey):
        sig = key.sign(payload, padding.PKCS1v15(), hashes.SHA256())
        return base64.b64encode(sig).decode("ascii"), "RSA-SHA256"
    raise ValueError("Unsupported private key type; expected Ed25519 or RSA private key PEM.")


class MoomooReadOnlyClient:
    """
    Session-scoped Moomoo OpenAPI Cloud REST Client (Read-Only `quote:read`).
    - Zero OpenD dependency
    - Zero trading/order endpoints
    - Auto-sanitized exceptions
    """

    def __init__(
        self,
        credentials: MoomooCredentials,
        http_session: Any | None = None,
        timeout: float = 10.0,
    ) -> None:
        self._creds = credentials
        self._http = http_session if http_session is not None else requests.Session()
        self._timeout = float(timeout)
        self._permissions_cache: dict[str, Any] = {}
        self._quota_cache: dict[str, Any] = {}

    @property
    def auth_mode(self) -> str:
        return self._creds.auth_mode

    @property
    def scope(self) -> str:
        return ALLOWED_SCOPE

    def wipe(self) -> None:
        """Destroy all in-memory credentials and session caches immediately."""
        self._creds.wipe()
        self._permissions_cache.clear()
        self._quota_cache.clear()

    def __repr__(self) -> str:
        return f"MoomooReadOnlyClient(auth_mode={self._creds.auth_mode!r}, scope={ALLOWED_SCOPE!r})"

    __str__ = __repr__

    def _build_auth_headers(self, method: str, path: str, body_bytes: bytes = b"") -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "X-MM-Scope": ALLOWED_SCOPE,
        }
        if self._creds.auth_mode == "oauth_token":
            tok = self._creds.access_token.strip()
            if not tok:
                raise MoomooAuthError("Missing OAuth 2.1 read-only Access Token.", status_code=401, reason_code="MISSING_TOKEN")
            headers["Authorization"] = f"Bearer {tok}"
            return headers

        # AppKey + Ed25519 / RSA-SHA256 signature mode
        app_key = self._creds.app_key.strip()
        pem = self._creds.private_key_pem.strip()
        if not app_key or not pem:
            raise MoomooAuthError("Missing AppKey or Private Key PEM for signature authentication.", status_code=401, reason_code="MISSING_KEY")

        ts = str(int(time.time()))
        nonce = secrets.token_hex(12)
        payload = build_canonical_signing_payload(method, path, ts, nonce, body_bytes)
        try:
            sig_b64, alg = sign_request_payload(pem, payload)
        except MoomooAuthError:
            raise
        except Exception as exc:
            clean_err = sanitize_sensitive_text(str(exc), self._creds.secret_values())
            raise MoomooAuthError(f"Private key signature generation failed: {clean_err}", status_code=401, reason_code="BAD_PRIVATE_KEY") from None

        headers["X-MM-AppKey"] = app_key
        headers["X-MM-Timestamp"] = ts
        headers["X-MM-Nonce"] = nonce
        headers["X-MM-Sign-Alg"] = alg
        headers["X-MM-Signature"] = sig_b64
        return headers

    def _request_readonly_get(self, endpoint_key: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if endpoint_key not in READONLY_ENDPOINTS:
            raise MoomooPermissionError(f"Endpoint '{endpoint_key}' is not in the physical read-only whitelist.", reason_code="DISALLOWED_ENDPOINT")

        path = READONLY_ENDPOINTS[endpoint_key]
        url = f"{self._creds.base_url}{path}"
        headers = self._build_auth_headers("GET", path, b"")

        try:
            resp = self._http.get(url, headers=headers, params=params or {}, timeout=self._timeout)
        except Exception as exc:
            safe_msg = sanitize_sensitive_text(str(exc), self._creds.secret_values())
            raise MoomooAPIError(f"Moomoo network request failed ({endpoint_key}): {safe_msg}", reason_code="NETWORK_ERROR") from None

        status = int(getattr(resp, "status_code", 500))
        if status in (401, 403):
            raw_txt = sanitize_sensitive_text(getattr(resp, "text", ""), self._creds.secret_values())
            raise MoomooAuthError(
                f"Moomoo authentication/permission rejected (HTTP {status}): {raw_txt[:180]}",
                status_code=status,
                reason_code="AUTH_REJECTED",
            )
        if status == 429:
            raw_txt = sanitize_sensitive_text(getattr(resp, "text", ""), self._creds.secret_values())
            raise MoomooQuotaError(
                f"Moomoo API rate limit / history quota exceeded (HTTP 429): {raw_txt[:180]}",
                status_code=429,
                reason_code="QUOTA_EXCEEDED",
            )
        if status >= 400:
            raw_txt = sanitize_sensitive_text(getattr(resp, "text", ""), self._creds.secret_values())
            raise MoomooAPIError(
                f"Moomoo API returned HTTP {status}: {raw_txt[:180]}",
                status_code=status,
                reason_code="HTTP_ERROR",
            )

        try:
            payload = resp.json()
        except Exception as exc:
            safe_msg = sanitize_sensitive_text(str(exc), self._creds.secret_values())
            raise MoomooAPIError(f"Invalid JSON from Moomoo endpoint '{endpoint_key}': {safe_msg}", reason_code="BAD_JSON") from None

        if isinstance(payload, dict):
            ret_code = payload.get("ret_code", 0)
            if ret_code not in (0, None, "0"):
                msg = sanitize_sensitive_text(payload.get("ret_msg", "Unknown API error"), self._creds.secret_values())
                if str(ret_code) in ("401", "403", "NO_PERMISSION"):
                    raise MoomooPermissionError(f"Moomoo market permission denied: {msg}", reason_code="NO_PERMISSION")
                if str(ret_code) in ("429", "QUOTA_EXCEEDED"):
                    raise MoomooQuotaError(f"Moomoo history quota exhausted: {msg}", reason_code="QUOTA_EXCEEDED")
                raise MoomooAPIError(f"Moomoo API error ({ret_code}): {msg}", reason_code="API_RET_ERROR")
            return payload.get("data", payload) if isinstance(payload.get("data"), dict) else payload
        return {"data": payload}

    def check_permissions(self) -> dict[str, Any]:
        """Query /api/v1.0/quote/permissions for US / MY / Options read permissions."""
        data = self._request_readonly_get("permissions")
        perms = {
            "scope": ALLOWED_SCOPE,
            "us_quote": str(data.get("us_quote", data.get("US", "UNKNOWN"))).upper(),
            "my_quote": str(data.get("my_quote", data.get("MY", "UNKNOWN"))).upper(),
            "us_options": str(data.get("us_options", data.get("US_OPTION", "UNKNOWN"))).upper(),
            "raw": data,
        }
        self._permissions_cache = perms
        return perms

    def check_history_quota(self) -> dict[str, Any]:
        """Query /api/v1.0/quote/quotas/history-kline for remaining 30-day K-line quota."""
        data = self._request_readonly_get("history_quota")
        total = int(data.get("total_quota", data.get("total", 0)) or 0)
        used = int(data.get("used_quota", data.get("used", 0)) or 0)
        remaining = int(data.get("remaining_quota", max(total - used, 0)) if data.get("remaining_quota") is not None else max(total - used, 0))
        quota = {
            "total_quota": total,
            "used_quota": used,
            "remaining_quota": remaining,
            "window_days": int(data.get("window_days", 30) or 30),
        }
        self._quota_cache = quota
        return quota

    def test_connection(self) -> dict[str, Any]:
        """Run full read-only handshake: permissions + history k-line quota."""
        perms = self.check_permissions()
        quota = self.check_history_quota()
        return {
            "connected": True,
            "auth_mode": self._creds.auth_mode,
            "scope": ALLOWED_SCOPE,
            "permissions": perms,
            "quota": quota,
        }

    def get_quote_snapshot(self, yahoo_symbol: str) -> dict[str, Any]:
        mm_sym = to_moomoo_symbol(yahoo_symbol)
        data = self._request_readonly_get("snapshot", params={"symbol": mm_sym})
        return {
            "symbol": yahoo_symbol.strip().upper(),
            "moomoo_symbol": mm_sym,
            "price": float(data.get("last_price", data.get("price", 0.0)) or 0.0),
            "open": float(data.get("open_price", data.get("open", 0.0)) or 0.0),
            "high": float(data.get("high_price", data.get("high", 0.0)) or 0.0),
            "low": float(data.get("low_price", data.get("low", 0.0)) or 0.0),
            "prev_close": float(data.get("prev_close_price", data.get("prev_close", 0.0)) or 0.0),
            "volume": float(data.get("volume", 0.0) or 0.0),
            "currency": str(data.get("currency", "MYR" if mm_sym.startswith("MY.") else "USD")),
            "source": "moomoo_rest",
        }

    def get_history_kline(self, yahoo_symbol: str, start: str, end: str, interval: str = "1d") -> list[dict[str, Any]]:
        if self._quota_cache and self._quota_cache.get("remaining_quota", 1) <= 0:
            raise MoomooQuotaError("Local cached Moomoo history K-line quota is 0; auto-fallback triggered.", status_code=429, reason_code="QUOTA_EXCEEDED")
        mm_sym = to_moomoo_symbol(yahoo_symbol)
        data = self._request_readonly_get(
            "history_kline",
            params={"symbol": mm_sym, "start": start, "end": end, "interval": interval, "rehab": "forward"},
        )
        bars = data.get("bars", data.get("list", []))
        if not isinstance(bars, list):
            return []
        return bars

    def get_fundamentals(self, yahoo_symbol: str) -> dict[str, Any]:
        mm_sym = to_moomoo_symbol(yahoo_symbol)
        data = self._request_readonly_get("fundamentals", params={"symbol": mm_sym})
        data["source"] = "moomoo_rest"
        data["symbol"] = yahoo_symbol.strip().upper()
        return data

    def get_option_chain(self, yahoo_symbol: str, expiry: str | None = None) -> dict[str, Any]:
        mm_sym = to_moomoo_symbol(yahoo_symbol)
        if mm_sym.startswith("MY."):
            return {"calls": [], "puts": [], "source": "moomoo_rest", "note": "Bursa Malaysia has no single-stock options"}
        params: dict[str, Any] = {"symbol": mm_sym}
        if expiry:
            params["expiry"] = expiry
        data = self._request_readonly_get("option_chain", params=params)
        data["source"] = "moomoo_rest"
        return data
