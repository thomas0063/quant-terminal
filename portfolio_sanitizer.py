"""
quant_lab/portfolio_sanitizer.py — Module B0: Bulletproof Portfolio Input & Covariance Sanitizer
=================================================================================================
Fixes the production ValueError crash (`int(raw_s or 0)` on NaN / formatted strings / fractional shares)
and hardens Bursa Malaysia (.KL), US equities (incl. fractional shares & dashed tickers like BRK-B),
cross-market holiday alignment, FX conversion, and Ledoit-Wolf covariance regularization.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd

_INVALID_TICKER_LITERALS = {"", "NAN", "NONE", "NULL", "NA", "N/A", "<NA>", "NAT", "INF", "-INF"}
_BURSA_FOUR_DIGIT_RE = re.compile(r"^\d{4}$")
_BURSA_KL_RE = re.compile(r"^\d{4}\.KL$")
_US_OR_GLOBAL_TICKER_RE = re.compile(r"^[A-Z0-9^][A-Z0-9.\-=^]{0,14}$")
_NUM_STRIP_PREFIX_RE = re.compile(r"^(?:USD|MYR|RM|US\$|\$)\s*", re.IGNORECASE)


def is_missing_value(val: Any) -> bool:
    """Return True for None, NaN, inf, pd.NA, pd.NaT, or blank/sentinel strings."""
    if val is None:
        return True
    if isinstance(val, bool):
        return False
    if isinstance(val, (int, np.integer)):
        return False
    if isinstance(val, (float, np.floating)):
        return not math.isfinite(float(val))
    try:
        if pd.isna(val):
            return True
    except Exception:
        pass
    if isinstance(val, str):
        s = val.strip().upper()
        return s in _INVALID_TICKER_LITERALS
    return False


def safe_parse_float(
    val: Any,
    default: float = 0.0,
    allow_negative: bool = False,
) -> float:
    """
    Safely parse any scalar/string/NaN/pd.NA into a finite Python float.
    Handles thousands commas ("1,000.5"), whitespace (" 200.0 "), signs, and currency prefixes.
    Never raises ValueError or TypeError.
    """
    if is_missing_value(val) or isinstance(val, bool):
        return float(default)

    if isinstance(val, (int, float, np.integer, np.floating)):
        f = float(val)
        if not math.isfinite(f):
            return float(default)
        if not allow_negative and f < 0.0:
            return float(default)
        return f

    try:
        text = str(val).strip()
        if not text:
            return float(default)
        # Remove currency symbols/prefixes, commas, underscores, and surrounding spaces
        text = _NUM_STRIP_PREFIX_RE.sub("", text).strip()
        text = text.replace(",", "").replace("_", "").replace(" ", "")
        if not text or text.upper() in _INVALID_TICKER_LITERALS:
            return float(default)
        f = float(text)
        if not math.isfinite(f):
            return float(default)
        if not allow_negative and f < 0.0:
            return float(default)
        return f
    except Exception:
        return float(default)


def normalize_ticker(raw_ticker: Any) -> str:
    """
    Normalize Bursa Malaysia & US stock tickers safely:
    - Strips whitespace, converts to uppercase;
    - Rejects NaN / None / blank cells -> returns "";
    - Bare 4-digit Bursa Malaysia numeric code (e.g. "5264", 5264, 5264.0) -> "5264.KL";
    - Already-suffixed Bursa code ("5264.KL", "1155.kl") -> "5264.KL";
    - Preserves US symbols including hyphen/dot tickers ("BRK-B", "BRK.B", "NVDA", "HIMS").
    """
    if is_missing_value(raw_ticker):
        return ""

    # Handle numeric values from Excel/DataFrame editors (e.g., 5264 or 5264.0)
    if isinstance(raw_ticker, (int, np.integer)):
        raw_str = f"{int(raw_ticker):04d}" if 0 < int(raw_ticker) < 10000 else str(int(raw_ticker))
    elif isinstance(raw_ticker, (float, np.floating)):
        fval = float(raw_ticker)
        if not math.isfinite(fval):
            return ""
        if fval.is_integer() and 0 < int(fval) < 10000:
            raw_str = f"{int(fval):04d}"
        else:
            raw_str = str(raw_ticker)
    else:
        raw_str = str(raw_ticker)

    cleaned = raw_str.strip().upper().replace(" ", "")
    if cleaned in _INVALID_TICKER_LITERALS:
        return ""

    # Handle numeric float string like "5264.0"
    if re.fullmatch(r"\d{4}\.0+", cleaned):
        cleaned = cleaned.split(".")[0]

    # Bare 4-digit Bursa code -> append .KL
    if _BURSA_FOUR_DIGIT_RE.match(cleaned):
        return f"{cleaned}.KL"

    if _BURSA_KL_RE.match(cleaned):
        return cleaned

    if not _US_OR_GLOBAL_TICKER_RE.match(cleaned):
        return ""

    return cleaned


def sanitize_fx_rate(raw_fx: Any, default: float = 4.45) -> float:
    """Guarantee a strictly positive, finite USD/MYR FX rate (prevents div-by-zero / NaN)."""
    fx = safe_parse_float(raw_fx, default=default, allow_negative=False)
    if not math.isfinite(fx) or fx <= 0.1 or fx > 50.0:
        return float(default)
    return float(fx)


def sanitize_cash(raw_cash: Any, default: float = 0.0) -> float:
    """Safely parse available cash >= 0.0 from float, int, NaN, or formatted string."""
    val = safe_parse_float(raw_cash, default=default, allow_negative=False)
    return max(0.0, float(val))


def sanitize_holdings_rows(
    holdings_list: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Clean raw rows from st.data_editor / JSON / dicts into normalized holdings:
    - Upgrades shares to float (full US fractional-share support like 0.5, 12.35, 1.2);
    - Aggregates duplicate tickers cleanly using share-weighted average cost;
    - Skips empty rows, NaN rows, missing tickers, and rows with shares <= 0;
    Returns (cleaned_holdings, skipped_diagnostics).
    """
    if holdings_list is None:
        return [], []
    if isinstance(holdings_list, pd.DataFrame):
        rows = holdings_list.to_dict(orient="records")
    elif isinstance(holdings_list, (list, tuple)):
        rows = list(holdings_list)
    else:
        return [], [{"row_index": 0, "reason": "Unsupported holdings container type"}]

    merged: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    skipped: list[dict[str, Any]] = []

    for idx, h in enumerate(rows):
        if not isinstance(h, dict):
            skipped.append({"row_index": idx, "raw": str(h), "reason": "non_dict_row"})
            continue

        raw_tk = (
            h.get("ticker")
            if not is_missing_value(h.get("ticker"))
            else (
                h.get("Ticker")
                if not is_missing_value(h.get("Ticker"))
                else (
                    h.get("symbol")
                    if not is_missing_value(h.get("symbol"))
                    else h.get("Symbol")
                )
            )
        )
        tk = normalize_ticker(raw_tk)

        raw_s = h.get("shares") if "shares" in h and not is_missing_value(h.get("shares")) else h.get("Shares")
        shares = safe_parse_float(raw_s, default=0.0, allow_negative=False)

        raw_c = (
            h.get("avg_cost")
            if "avg_cost" in h and not is_missing_value(h.get("avg_cost"))
            else (
                h.get("Avg_Cost")
                if "Avg_Cost" in h and not is_missing_value(h.get("Avg_Cost"))
                else h.get("cost")
            )
        )
        avg_cost = safe_parse_float(raw_c, default=0.0, allow_negative=False)

        if not tk:
            # Completely blank row in dynamic data_editor -> skip quietly unless shares > 0
            if shares > 0:
                skipped.append({"row_index": idx, "ticker": str(raw_tk), "reason": "missing_or_invalid_ticker"})
            continue

        if shares <= 0.0:
            skipped.append({"row_index": idx, "ticker": tk, "reason": "non_positive_or_nan_shares"})
            continue

        if tk not in merged:
            merged[tk] = {"ticker": tk, "shares": float(shares), "avg_cost": float(avg_cost)}
            order.append(tk)
        else:
            prev = merged[tk]
            tot_sh = prev["shares"] + float(shares)
            if tot_sh > 0:
                if prev["avg_cost"] > 0 and avg_cost > 0:
                    w_cost = (prev["shares"] * prev["avg_cost"] + float(shares) * avg_cost) / tot_sh
                else:
                    w_cost = prev["avg_cost"] if prev["avg_cost"] > 0 else avg_cost
                prev["shares"] = tot_sh
                prev["avg_cost"] = float(w_cost)

    cleaned = [merged[tk] for tk in order]
    return cleaned, skipped


def format_shares(val: float, is_malaysia: bool = False) -> str:
    """Format whole shares as clean integers and US fractional shares up to 4 decimals."""
    v = float(val)
    if not math.isfinite(v):
        return "0"
    if is_malaysia or abs(v - round(v)) < 1e-6:
        return f"{int(round(v)):,}"
    return f"{v:,.4f}".rstrip("0").rstrip(".")


def format_signed_shares(val: float, is_malaysia: bool = False) -> str:
    """Format signed share deltas cleanly without crashing on floats (`+d` crash fix)."""
    v = float(val)
    if not math.isfinite(v) or abs(v) < 1e-6:
        return "0"
    sign = "+" if v > 0 else "-"
    return f"{sign}{format_shares(abs(v), is_malaysia=is_malaysia)}"


def align_cross_market_prices(
    df_prices: pd.DataFrame,
    ordered_tickers: list[str],
    ffill_limit: int = 5,
) -> pd.DataFrame:
    """
    Align multi-market (e.g. Bursa Malaysia + US) daily close prices safely:
    - Normalizes index to timezone-naive calendar dates (outer join semantics);
    - Reindexes columns strictly in `ordered_tickers` order;
    - Applies bounded forward-fill across cross-market public holidays so `dropna()`
      never wipes out overlapping trading history.
    """
    if df_prices is None or df_prices.empty or not ordered_tickers:
        return pd.DataFrame(columns=list(ordered_tickers))

    df = df_prices.copy()
    try:
        idx = pd.to_datetime(df.index)
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_localize(None)
        df.index = idx.normalize()
        df = df.groupby(level=0).last().sort_index()
    except Exception:
        pass

    # Uppercase column names for safe matching
    df.columns = [str(c).strip().upper() for c in df.columns]
    present = [t for t in ordered_tickers if t in df.columns]
    if not present:
        return pd.DataFrame(columns=list(ordered_tickers))

    sub = df[present].apply(pd.to_numeric, errors="coerce")
    sub = sub.ffill(limit=max(1, int(ffill_limit)))
    # Fill leading gaps up to 5 trading days for newly listed / staggered holiday openings
    sub = sub.bfill(limit=max(1, int(ffill_limit)))
    sub = sub.dropna(how="all")
    return sub


def ledoit_wolf_shrinkage_cov(
    returns_df: pd.DataFrame,
    ordered_tickers: list[str] | None = None,
    annualize: float = 252.0,
    min_var_floor: float = 0.015,
    ridge_eps: float = 1e-4,
) -> np.ndarray:
    """
    Analytical Ledoit-Wolf shrinkage covariance estimator toward the scaled-identity
    target mu * I, plus PSD eigenvalue clipping and tiny diagonal regularization.
    Strictly zero-look-ahead (operates only on the passed `returns_df` slice).
    Guaranteed well-conditioned & invertible even for:
    - N = 1 single asset
    - Zero-variance / suspended stocks
    - Collinear or short-history holdings (T < N)
    - Missing columns in `ordered_tickers`
    """
    tickers = list(ordered_tickers) if ordered_tickers is not None else list(returns_df.columns)
    n = len(tickers)
    if n == 0:
        return np.zeros((0, 0), dtype=float)

    default_cov = np.eye(n, dtype=float) * 0.08
    if returns_df is None or returns_df.empty:
        return default_cov

    # Build aligned return matrix with zero-fill only for missing columns (handled below)
    present_mask = [t in returns_df.columns for t in tickers]
    if not any(present_mask):
        return default_cov

    present_tickers = [t for t, ok in zip(tickers, present_mask) if ok]
    sub_ret = returns_df[present_tickers].replace([np.inf, -np.inf], np.nan).dropna(how="any")

    if len(sub_ret) < 5:
        # Fallback to pairwise / diagonal variances if joint overlap is tiny
        cov_full = default_cov.copy()
        for i, tk in enumerate(tickers):
            if tk in returns_df.columns:
                s = returns_df[tk].replace([np.inf, -np.inf], np.nan).dropna()
                if len(s) >= 2:
                    v = float(np.var(s.values, ddof=1) * annualize)
                    if math.isfinite(v) and v > 1e-6:
                        cov_full[i, i] = max(v, min_var_floor)
        return cov_full

    X = sub_ret.values.astype(float)
    T, p = X.shape
    X_centered = X - np.mean(X, axis=0, keepdims=True)
    sample_cov = (X_centered.T @ X_centered) / float(T)

    # Ledoit-Wolf (2004) "A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices"
    mu_trace = float(np.trace(sample_cov)) / float(p)
    target = mu_trace * np.eye(p, dtype=float)

    delta_mat = sample_cov - target
    delta_sq = float(np.sum(delta_mat * delta_mat))

    # Estimate asymptotic variance of sample covariance entries (phi_hat / T)
    X2 = X_centered * X_centered
    sum_sq_outer = float(np.sum((X2.T @ X2) / float(T) - sample_cov * sample_cov))
    beta_bar_sq = max(0.0, sum_sq_outer / float(T))

    if delta_sq <= 1e-16:
        shrinkage = 1.0
    else:
        shrinkage = float(np.clip(beta_bar_sq / delta_sq, 0.05, 1.0))

    shrunk_sub = ((1.0 - shrinkage) * sample_cov + shrinkage * target) * float(annualize)

    # Embed into full (n, n) matrix in exact `ordered_tickers` order
    cov_full = default_cov.copy()
    idx_map = [i for i, ok in enumerate(present_mask) if ok]
    for a_sub, a_full in enumerate(idx_map):
        for b_sub, b_full in enumerate(idx_map):
            val = float(shrunk_sub[a_sub, b_sub])
            cov_full[a_full, b_full] = val if math.isfinite(val) else (0.08 if a_full == b_full else 0.0)

    # Symmetrize & enforce strict positive-definiteness (PSD floor + ridge)
    cov_full = 0.5 * (cov_full + cov_full.T)
    eigvals, eigvecs = np.linalg.eigh(cov_full)
    eigvals = np.maximum(eigvals, max(min_var_floor * 0.25, ridge_eps))
    cov_psd = (eigvecs * eigvals) @ eigvecs.T
    cov_psd = 0.5 * (cov_psd + cov_psd.T) + ridge_eps * np.eye(n, dtype=float)

    # Ensure each diagonal variance is realistic (guards zero-variance / suspended ticker)
    for i in range(n):
        if cov_psd[i, i] < min_var_floor:
            cov_psd[i, i] = min_var_floor

    return cov_psd
