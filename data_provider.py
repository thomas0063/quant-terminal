"""
quant_lab/data_provider.py — Module D1: Dual-Source Session-Isolated Data Provider Factory
==========================================================================================
Security & Routing Guarantees:
1. Public Mode (Default): Zero credentials required; uses free `yfinance` + credential-free
   local cache keyed strictly by `(symbol, interval, start, end, provider_name)`.
2. Hybrid Moomoo BYOK Mode: Activated ONLY within the current visitor's `st.session_state`:
   - Single-stock snapshots, US/MY adjusted quotes, fundamentals, and real-time option chains
     prefer Moomoo Cloud REST API (`quote:read`).
   - Bulk historical backtests (`purpose="backtest"`) and CBOE macro indices
     (`^VIX`, `^VIX3M`, `^SKEW`, `^VVIX`) ALWAYS route to `yfinance` + local cache when
     `protect_history_quota=True` (default ON), protecting Moomoo 30-day K-line quotas.
3. Zero Cross-Session Leakage: Credentials and client objects NEVER enter `@st.cache_resource`,
   `@st.cache_data`, disk files, URL params, or module globals.
4. Seamless Auto-Fallback: On token expiration (401/403), missing permission, quota exhaustion
   (429), or network error, automatically falls back to `yfinance` with sanitized user notice.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, MutableMapping

import pandas as pd
import yfinance as yf

from quant_lab.moomoo_client import (
    MoomooAPIError,
    MoomooCredentials,
    MoomooReadOnlyClient,
    sanitize_sensitive_text,
)

# Session-state keys (ephemeral per browser session ONLY — NEVER persisted to disk or global cache)
SESSION_KEY_CREDS = "_qlab_moomoo_creds_ephemeral"
SESSION_KEY_CLIENT = "_qlab_moomoo_client_ephemeral"
SESSION_KEY_CONN_INFO = "_qlab_moomoo_conn_info"
SESSION_KEY_QUOTA_GUARD = "_qlab_moomoo_protect_history_quota"
SESSION_KEY_FALLBACK_LOG = "_qlab_moomoo_fallback_log"

CBOE_MACRO_INDICES = frozenset({"^VIX", "^VIX3M", "^SKEW", "^VVIX", "^GSPC", "^TNX", "^KLSE"})

CACHE_DIR = Path(__file__).resolve().parent / "cache"

# Credential-free public market data memory cache: key = (symbol, interval, start, end, provider_name)
_PUBLIC_HISTORY_CACHE: dict[tuple[str, str, str, str, str], pd.DataFrame] = {}


def make_public_cache_key(
    symbol: str,
    interval: str,
    start: str,
    end: str,
    provider_name: str,
) -> tuple[str, str, str, str, str]:
    """Build strictly credential-free public cache key."""
    return (
        str(symbol).strip().upper(),
        str(interval).strip().lower(),
        str(start or "").strip(),
        str(end or "").strip(),
        str(provider_name).strip().lower(),
    )


def _normalize_ohlcv_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [c[0] for c in out.columns]
    try:
        idx = pd.to_datetime(out.index)
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_localize(None)
        out.index = idx.normalize()
        out = out.groupby(level=0).last().sort_index()
    except Exception:
        pass
    keep = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in out.columns]
    return out[keep].apply(pd.to_numeric, errors="coerce").dropna(subset=["Close"]) if "Close" in keep else out


def _cache_file_path(symbol: str, interval: str, start: str, end: str) -> Path:
    safe_sym = str(symbol).strip().upper().replace("^", "IDX_").replace(".", "_").replace("/", "_")
    return CACHE_DIR / f"yf_{safe_sym}_{interval}_{start}_{end}.csv"


class PublicYFinanceProvider:
    """Default public zero-credential DataProvider backed by free yfinance + local CSV cache."""

    provider_name = "yfinance_public"

    def __init__(self, use_disk_cache: bool = True) -> None:
        self.use_disk_cache = bool(use_disk_cache)
        self.last_source_used: str = self.provider_name
        self.last_fallback_notice: str = ""

    def get_quote_snapshot(self, symbol: str) -> dict[str, Any]:
        sym = str(symbol).strip().upper()
        self.last_source_used = self.provider_name
        try:
            t = yf.Ticker(sym)
            h = t.history(period="5d", interval="1d")
            h = _normalize_ohlcv_df(h)
            if not h.empty:
                last = h.iloc[-1]
                prev_c = float(h["Close"].iloc[-2]) if len(h) >= 2 else float(last["Close"])
                return {
                    "symbol": sym,
                    "price": float(last["Close"]),
                    "open": float(last.get("Open", last["Close"])),
                    "high": float(last.get("High", last["Close"])),
                    "low": float(last.get("Low", last["Close"])),
                    "prev_close": prev_c,
                    "volume": float(last.get("Volume", 0.0)),
                    "currency": "MYR" if sym.endswith(".KL") else "USD",
                    "source": self.provider_name,
                }
        except Exception:
            pass
        return {"symbol": sym, "price": 0.0, "source": self.provider_name, "error": "Snapshot unavailable"}

    def get_history(
        self,
        symbol: str,
        start: str,
        end: str,
        interval: str = "1d",
        purpose: str = "research",
    ) -> pd.DataFrame:
        sym = str(symbol).strip().upper()
        self.last_source_used = self.provider_name
        ckey = make_public_cache_key(sym, interval, start, end, self.provider_name)
        if ckey in _PUBLIC_HISTORY_CACHE:
            return _PUBLIC_HISTORY_CACHE[ckey].copy()

        cache_path = _cache_file_path(sym, interval, start, end)
        if self.use_disk_cache and cache_path.exists():
            try:
                cached_df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
                cached_df = _normalize_ohlcv_df(cached_df)
                if not cached_df.empty:
                    _PUBLIC_HISTORY_CACHE[ckey] = cached_df
                    return cached_df.copy()
            except Exception:
                pass

        try:
            raw = yf.download(sym, start=start, end=end, interval=interval, auto_adjust=True, progress=False)
            df = _normalize_ohlcv_df(raw)
        except Exception:
            df = pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

        if not df.empty:
            _PUBLIC_HISTORY_CACHE[ckey] = df
            if self.use_disk_cache:
                try:
                    CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    df.to_csv(cache_path)
                except Exception:
                    pass
        return df.copy()

    def get_fundamentals(self, symbol: str) -> dict[str, Any]:
        sym = str(symbol).strip().upper()
        self.last_source_used = self.provider_name
        try:
            info = yf.Ticker(sym).info or {}
            return {
                "symbol": sym,
                "name": info.get("shortName") or info.get("longName") or sym,
                "sector": info.get("sector", "Unknown"),
                "trailingPE": info.get("trailingPE"),
                "marketCap": info.get("marketCap"),
                "dividendYield": info.get("dividendYield"),
                "source": self.provider_name,
            }
        except Exception:
            return {"symbol": sym, "source": self.provider_name}

    def get_option_chain(self, symbol: str, expiry: str | None = None) -> dict[str, Any]:
        sym = str(symbol).strip().upper()
        self.last_source_used = self.provider_name
        if sym.endswith(".KL"):
            return {"calls": [], "puts": [], "source": self.provider_name, "note": "No Bursa single-stock options"}
        try:
            t = yf.Ticker(sym)
            exps = tuple(t.options or ())
            if not exps:
                return {"calls": [], "puts": [], "source": self.provider_name}
            chosen = expiry if (expiry and expiry in exps) else exps[0]
            ch = t.option_chain(chosen)
            return {
                "expiry": chosen,
                "expirations": list(exps),
                "calls": ch.calls.to_dict(orient="records") if ch.calls is not None else [],
                "puts": ch.puts.to_dict(orient="records") if ch.puts is not None else [],
                "source": self.provider_name,
            }
        except Exception:
            return {"calls": [], "puts": [], "source": self.provider_name}

    def get_macro_index(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        return self.get_history(symbol, start=start, end=end, interval="1d", purpose="macro")

    def get_multi_asset_close(
        self,
        symbols: list[str],
        start: str,
        end: str,
        purpose: str = "backtest",
    ) -> pd.DataFrame:
        series_map: dict[str, pd.Series] = {}
        for sym in symbols:
            clean = str(sym).strip().upper()
            df = self.get_history(clean, start=start, end=end, interval="1d", purpose=purpose)
            if not df.empty and "Close" in df.columns:
                series_map[clean] = df["Close"]
        if not series_map:
            return pd.DataFrame()
        return pd.DataFrame(series_map).sort_index()


class HybridMoomooDataProvider:
    """
    Hybrid Dual-Source BYOK Provider (Session-Scoped ONLY):
    - Routes single-stock snapshots, quotes, fundamentals, and live option chains to Moomoo Cloud REST.
    - Routes bulk backtests & CBOE macro indices (^VIX, ^VIX3M, ^SKEW, ^VVIX) strictly to yfinance + cache.
    - Automatically falls back to yfinance on 401/403/429/permission/network errors without crashing.
    """

    provider_name = "moomoo_byok_hybrid"

    def __init__(
        self,
        moomoo_client: MoomooReadOnlyClient,
        fallback_provider: PublicYFinanceProvider | None = None,
        protect_history_quota: bool = True,
    ) -> None:
        self._mm = moomoo_client
        self._yf = fallback_provider if fallback_provider is not None else PublicYFinanceProvider()
        self.protect_history_quota = bool(protect_history_quota)
        self.last_source_used: str = self.provider_name
        self.last_fallback_notice: str = ""

    def _record_fallback(self, op_name: str, exc: Exception) -> None:
        clean = sanitize_sensitive_text(str(exc))
        self.last_source_used = f"{self._yf.provider_name} (fallback)"
        self.last_fallback_notice = f"Moomoo {op_name} unavailable ({clean}); seamlessly fell back to yfinance."

    def get_quote_snapshot(self, symbol: str) -> dict[str, Any]:
        sym = str(symbol).strip().upper()
        if sym in CBOE_MACRO_INDICES:
            self.last_source_used = self._yf.provider_name
            return self._yf.get_quote_snapshot(sym)
        try:
            snap = self._mm.get_quote_snapshot(sym)
            self.last_source_used = "moomoo_rest"
            self.last_fallback_notice = ""
            return snap
        except MoomooAPIError as exc:
            self._record_fallback("snapshot", exc)
            res = self._yf.get_quote_snapshot(sym)
            res["fallback_notice"] = self.last_fallback_notice
            return res

    def get_history(
        self,
        symbol: str,
        start: str,
        end: str,
        interval: str = "1d",
        purpose: str = "research",
    ) -> pd.DataFrame:
        sym = str(symbol).strip().upper()
        # Quota protection & CBOE macro rule: bulk backtests & CBOE indices ALWAYS route to yfinance + cache
        if sym in CBOE_MACRO_INDICES or (self.protect_history_quota and purpose in ("backtest", "macro")):
            self.last_source_used = self._yf.provider_name
            return self._yf.get_history(sym, start=start, end=end, interval=interval, purpose=purpose)

        try:
            bars = self._mm.get_history_kline(sym, start=start, end=end, interval=interval)
            if bars:
                df = pd.DataFrame(bars)
                rename_map = {
                    "time_key": "Date", "date": "Date", "timestamp": "Date",
                    "open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume",
                }
                df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
                if "Date" in df.columns:
                    df["Date"] = pd.to_datetime(df["Date"])
                    df = df.set_index("Date")
                norm_df = _normalize_ohlcv_df(df)
                if not norm_df.empty:
                    self.last_source_used = "moomoo_rest"
                    self.last_fallback_notice = ""
                    return norm_df
            raise MoomooAPIError("Empty K-line bars returned by Moomoo", reason_code="EMPTY_DATA")
        except MoomooAPIError as exc:
            self._record_fallback("history_kline", exc)
            return self._yf.get_history(sym, start=start, end=end, interval=interval, purpose=purpose)

    def get_fundamentals(self, symbol: str) -> dict[str, Any]:
        sym = str(symbol).strip().upper()
        try:
            res = self._mm.get_fundamentals(sym)
            self.last_source_used = "moomoo_rest"
            self.last_fallback_notice = ""
            return res
        except MoomooAPIError as exc:
            self._record_fallback("fundamentals", exc)
            res = self._yf.get_fundamentals(sym)
            res["fallback_notice"] = self.last_fallback_notice
            return res

    def get_option_chain(self, symbol: str, expiry: str | None = None) -> dict[str, Any]:
        sym = str(symbol).strip().upper()
        try:
            res = self._mm.get_option_chain(sym, expiry=expiry)
            self.last_source_used = "moomoo_rest"
            self.last_fallback_notice = ""
            return res
        except MoomooAPIError as exc:
            self._record_fallback("option_chain", exc)
            res = self._yf.get_option_chain(sym, expiry=expiry)
            res["fallback_notice"] = self.last_fallback_notice
            return res

    def get_macro_index(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        self.last_source_used = self._yf.provider_name
        return self._yf.get_macro_index(symbol, start=start, end=end)

    def get_multi_asset_close(
        self,
        symbols: list[str],
        start: str,
        end: str,
        purpose: str = "backtest",
    ) -> pd.DataFrame:
        # Always respects protect_history_quota for bulk backtests
        if self.protect_history_quota and purpose == "backtest":
            self.last_source_used = self._yf.provider_name
            return self._yf.get_multi_asset_close(symbols, start=start, end=end, purpose="backtest")
        series_map: dict[str, pd.Series] = {}
        for sym in symbols:
            df = self.get_history(sym, start=start, end=end, interval="1d", purpose=purpose)
            if not df.empty and "Close" in df.columns:
                series_map[str(sym).strip().upper()] = df["Close"]
        return pd.DataFrame(series_map).sort_index() if series_map else pd.DataFrame()


def _resolve_session_state(session_state: MutableMapping[str, Any] | None = None) -> MutableMapping[str, Any]:
    if session_state is not None:
        return session_state
    try:
        import streamlit as st
        return st.session_state
    except Exception:
        return {}


def activate_moomoo_session(
    credentials: MoomooCredentials,
    session_state: MutableMapping[str, Any] | None = None,
    http_session: Any | None = None,
    protect_history_quota: bool = True,
) -> dict[str, Any]:
    """
    Validate credentials via read-only handshake and store client ONLY inside caller's `session_state`.
    Never writes to disk or global caches.
    """
    ss = _resolve_session_state(session_state)
    client = MoomooReadOnlyClient(credentials=credentials, http_session=http_session)
    conn_info = client.test_connection()
    ss[SESSION_KEY_CREDS] = credentials
    ss[SESSION_KEY_CLIENT] = client
    ss[SESSION_KEY_CONN_INFO] = conn_info
    ss[SESSION_KEY_QUOTA_GUARD] = bool(protect_history_quota)
    return conn_info


def wipe_moomoo_session_credentials(session_state: MutableMapping[str, Any] | None = None) -> None:
    """Immediately destroy all Moomoo tokens, private keys, and client instances from memory."""
    ss = _resolve_session_state(session_state)
    client = ss.get(SESSION_KEY_CLIENT)
    if client is not None and hasattr(client, "wipe"):
        client.wipe()
    creds = ss.get(SESSION_KEY_CREDS)
    if creds is not None and hasattr(creds, "wipe"):
        creds.wipe()
    for key in (
        SESSION_KEY_CREDS,
        SESSION_KEY_CLIENT,
        SESSION_KEY_CONN_INFO,
        SESSION_KEY_QUOTA_GUARD,
        SESSION_KEY_FALLBACK_LOG,
    ):
        ss.pop(key, None)


def get_data_provider(
    session_state: MutableMapping[str, Any] | None = None,
    fallback_provider: PublicYFinanceProvider | None = None,
) -> PublicYFinanceProvider | HybridMoomooDataProvider:
    """
    Session-isolated DataProvider factory.
    - Returns HybridMoomooDataProvider ONLY if THIS session has an authenticated MoomooReadOnlyClient.
    - Returns PublicYFinanceProvider for all other visitors (zero cross-session leakage).
    """
    ss = _resolve_session_state(session_state)
    yf_prov = fallback_provider if fallback_provider is not None else PublicYFinanceProvider()
    client = ss.get(SESSION_KEY_CLIENT)
    if isinstance(client, MoomooReadOnlyClient):
        protect = bool(ss.get(SESSION_KEY_QUOTA_GUARD, True))
        return HybridMoomooDataProvider(
            moomoo_client=client,
            fallback_provider=yf_prov,
            protect_history_quota=protect,
        )
    return yf_prov
