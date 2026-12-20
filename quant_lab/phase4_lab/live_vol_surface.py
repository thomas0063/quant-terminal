"""
quant_lab/phase4_lab/live_vol_surface.py — Phase 4 Task 4B: Live V1 Option Volatility Surface Track
===================================================================================================
Reuses Phase 3's mathematically verified `quant_lab/research_lab/vol_surface.py` formula library
(zero code duplication) and connects it to live option chains through the session-scoped Module D1
`get_data_provider()` factory:
1. Dual-Source Live Routing: Moomoo BYOK REST first -> seamless auto-fallback to `yfinance` live
   option chain on missing credentials, HTTP 401/403/429, or empty data (zero crashes).
2. Institutional Dirty-Quote Filter: removes bid <= 0, ask <= bid, wide relative spreads, illiquid
   contracts, and corrupt outlier IVs before computing Black-Scholes Delta wing interpolation.
3. Extracts 25-Delta Put (sigma_P), 50-Delta ATM (sigma_A), and 25-Delta Call (sigma_C) for front
   (T1) and back (T2) maturities -> Level L, 25D Skew RR, Curvature BF, Forward Volatility sigma_fwd
   (with total-variance monotonicity guardrail), and Gamma-Vega factor exposure decomposition.
4. Credential-Free Daily Snapshot Persistence: writes strictly numeric surface snapshots to
   `quant_lab/cache/vol_surface_snapshots/` (git-ignored) with ZERO API keys or headers.
"""

from __future__ import annotations

import datetime
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from quant_lab.data_provider import get_data_provider
from quant_lab.research_lab.vol_surface import (
    compute_forward_volatility,
    compute_surface_three_factors,
    decompose_surface_exposures,
)

SNAPSHOT_DIR = Path(__file__).resolve().parent.parent / "cache" / "vol_surface_snapshots"


def compute_bs_delta(
    spot: float,
    strike: float,
    t_years: float,
    rf: float,
    iv: float,
    q_yield: float = 0.0,
    is_call: bool = True,
) -> float:
    """Exact Black-Scholes European option Delta."""
    S = float(spot)
    K = float(strike)
    T = max(float(t_years), 1e-6)
    sig = max(float(iv), 1e-4)
    if S <= 0.0 or K <= 0.0:
        return 0.0
    d1 = (math.log(S / K) + (float(rf) - float(q_yield) + 0.5 * sig * sig) * T) / (sig * math.sqrt(T))
    disc_q = math.exp(-float(q_yield) * T)
    if is_call:
        return float(disc_q * norm.cdf(d1))
    return float(disc_q * (norm.cdf(d1) - 1.0))


def _coerce_float(v: Any) -> float:
    try:
        if v is None or isinstance(v, bool):
            return math.nan
        f = float(v)
        return f if math.isfinite(f) else math.nan
    except Exception:
        return math.nan


def filter_dirty_option_quotes(
    rows: list[dict[str, Any]] | pd.DataFrame,
    spot: float,
    max_rel_spread: float = 0.45,
    min_open_interest: int = 5,
    iv_min: float = 0.03,
    iv_max: float = 3.50,
    moneyness_band: tuple[float, float] = (0.60, 1.50),
    iv_unit: str = "decimal",
) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Institutional live option dirty-quote filter:
    Drops contracts with bid <= 0, crossed/zero ask, excessive relative bid-ask spread,
    dead liquidity (volume == 0 and openInterest < min_open_interest), corrupt IV, or extreme
    far-out-of-the-money strikes.
    """
    df = rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows or [])
    stats = {
        "raw_count": int(len(df)),
        "dropped_bad_bid_ask": 0,
        "dropped_wide_spread": 0,
        "dropped_illiquid": 0,
        "dropped_bad_iv": 0,
        "dropped_moneyness": 0,
        "clean_count": 0,
    }
    if df.empty:
        return pd.DataFrame(columns=["strike", "bid", "ask", "mid", "iv", "volume", "openInterest"]), stats

    # Normalize potential Moomoo / Yahoo field aliases
    rename_aliases = {
        "strike_price": "strike",
        "implied_volatility": "impliedVolatility",
        "iv": "impliedVolatility",
        "open_interest": "openInterest",
        "bid_price": "bid",
        "ask_price": "ask",
    }
    df = df.rename(columns={k: v for k, v in rename_aliases.items() if k in df.columns and v not in df.columns})

    clean_rows: list[dict[str, Any]] = []
    S = max(float(spot), 1e-6)

    for _, row in df.iterrows():
        strike = _coerce_float(row.get("strike"))
        bid = _coerce_float(row.get("bid"))
        ask = _coerce_float(row.get("ask"))
        iv = _coerce_float(row.get("impliedVolatility"))
        vol = _coerce_float(row.get("volume"))
        oi = _coerce_float(row.get("openInterest"))
        vol_i = int(vol) if math.isfinite(vol) and vol > 0 else 0
        oi_i = int(oi) if math.isfinite(oi) and oi > 0 else 0

        if not (math.isfinite(strike) and strike > 0.0 and math.isfinite(bid) and math.isfinite(ask) and bid > 0.0 and ask >= bid):
            stats["dropped_bad_bid_ask"] += 1
            continue

        mid = 0.5 * (bid + ask)
        rel_spread = (ask - bid) / max(mid, 1e-6)
        if rel_spread > float(max_rel_spread):
            stats["dropped_wide_spread"] += 1
            continue

        if vol_i == 0 and oi_i < int(min_open_interest):
            stats["dropped_illiquid"] += 1
            continue

        if iv_unit == "percent" and math.isfinite(iv):
            iv = iv / 100.0
        if not (math.isfinite(iv) and float(iv_min) <= iv <= float(iv_max)):
            stats["dropped_bad_iv"] += 1
            continue

        ratio = strike / S
        if not (moneyness_band[0] <= ratio <= moneyness_band[1]):
            stats["dropped_moneyness"] += 1
            continue

        clean_rows.append({
            "strike": strike,
            "bid": bid,
            "ask": ask,
            "mid": mid,
            "rel_spread": rel_spread,
            "iv": iv,
            "volume": vol_i,
            "openInterest": oi_i,
        })

    clean_df = pd.DataFrame(clean_rows).sort_values("strike").reset_index(drop=True) if clean_rows else pd.DataFrame(
        columns=["strike", "bid", "ask", "mid", "rel_spread", "iv", "volume", "openInterest"]
    )
    stats["clean_count"] = int(len(clean_df))
    return clean_df, stats


def _interp_iv_at_target_delta(df_clean: pd.DataFrame, target_delta: float) -> float | None:
    if df_clean.empty or "delta" not in df_clean.columns:
        return None
    sub = df_clean[["delta", "iv"]].dropna().sort_values("delta")
    if sub.empty:
        return None
    deltas = sub["delta"].values.astype(float)
    ivs = sub["iv"].values.astype(float)
    if len(deltas) == 1:
        return float(ivs[0])
    # Clamp cleanly to boundary if target_delta is just outside observed quotes
    return float(np.interp(float(target_delta), deltas, ivs))


def extract_surface_slice_from_chain(
    calls_raw: list[dict[str, Any]] | pd.DataFrame,
    puts_raw: list[dict[str, Any]] | pd.DataFrame,
    spot: float,
    t_years: float,
    rf: float = 0.04,
    q_yield: float = 0.0,
    max_rel_spread: float = 0.45,
    min_open_interest: int = 5,
) -> dict[str, Any]:
    """
    Filter dirty quotes and extract 25-Delta Put (sigma_P), 50-Delta ATM (sigma_A), and 25-Delta
    Call (sigma_C) IVs + orthogonal 3-factor decomposition (L, RR, BF) for a single expiry slice.
    """
    c_clean, c_stats = filter_dirty_option_quotes(calls_raw, spot, max_rel_spread=max_rel_spread, min_open_interest=min_open_interest)
    p_clean, p_stats = filter_dirty_option_quotes(puts_raw, spot, max_rel_spread=max_rel_spread, min_open_interest=min_open_interest)

    if not c_clean.empty:
        c_clean["delta"] = [compute_bs_delta(spot, k, t_years, rf, iv, q_yield, is_call=True) for k, iv in zip(c_clean["strike"], c_clean["iv"])]
    if not p_clean.empty:
        p_clean["delta"] = [compute_bs_delta(spot, k, t_years, rf, iv, q_yield, is_call=False) for k, iv in zip(p_clean["strike"], p_clean["iv"])]

    sigma_p = _interp_iv_at_target_delta(p_clean, -0.25)
    sigma_c = _interp_iv_at_target_delta(c_clean, +0.25)

    atm_candidates = []
    a_c = _interp_iv_at_target_delta(c_clean, +0.50)
    a_p = _interp_iv_at_target_delta(p_clean, -0.50)
    if a_c is not None:
        atm_candidates.append(a_c)
    if a_p is not None:
        atm_candidates.append(a_p)
    sigma_a = float(np.mean(atm_candidates)) if atm_candidates else None

    if sigma_a is None:
        return {
            "ok": False,
            "reason": "No clean liquid contracts survived dirty-quote filtering.",
            "calls_stats": c_stats,
            "puts_stats": p_stats,
        }

    # If one wing is absent in sparse chains, conservatively anchor it to ATM so factors stay finite
    sp = float(sigma_p) if sigma_p is not None else float(sigma_a)
    sc = float(sigma_c) if sigma_c is not None else float(sigma_a)
    factors = compute_surface_three_factors(sp, float(sigma_a), sc)

    return {
        "ok": True,
        "t_years": float(t_years),
        "sigma_put_25d": sp,
        "sigma_atm": float(sigma_a),
        "sigma_call_25d": sc,
        "level": factors["level"],
        "risk_reversal": factors["risk_reversal"],
        "butterfly": factors["butterfly"],
        "calls_stats": c_stats,
        "puts_stats": p_stats,
        "calls_clean_df": c_clean,
        "puts_clean_df": p_clean,
    }


def _select_front_and_back_expiries(expirations: list[str], as_of: datetime.date) -> tuple[str | None, str | None]:
    """Pick clean near-month (~14–45 DTE) and back-month (~45–120 DTE) expirations."""
    parsed: list[tuple[int, str]] = []
    for e in expirations:
        try:
            dt = datetime.date.fromisoformat(str(e)[:10])
            dte = (dt - as_of).days
            if dte >= 7:
                parsed.append((dte, str(e)[:10]))
        except Exception:
            continue
    parsed.sort()
    if not parsed:
        return None, None
    # Front: closest to 30 DTE
    front = min(parsed, key=lambda x: abs(x[0] - 30))
    # Back: strictly further than front, closest to 90 DTE
    later = [p for p in parsed if p[0] >= front[0] + 14]
    back = min(later, key=lambda x: abs(x[0] - 90)) if later else (parsed[-1] if parsed[-1][0] > front[0] else None)
    return front[1], (back[1] if back is not None else None)


def fetch_live_vol_surface(
    symbol: str,
    spot: float,
    rf: float = 0.04,
    q_yield: float = 0.0,
    provider: Any | None = None,
    as_of_date: datetime.date | None = None,
    front_expiry: str | None = None,
    back_expiry: str | None = None,
) -> dict[str, Any]:
    """
    End-to-end Live V1 Volatility Surface builder via session-scoped `DataProvider`:
    - Moomoo BYOK first -> automatic fallback to `yfinance` live option chain.
    - Never crashes on Bursa `.KL` stocks, HTTP 401/403/429, or empty chains.
    """
    sym = str(symbol or "").strip().upper()
    as_of = as_of_date or datetime.date.today()

    if sym.endswith(".KL"):
        return {
            "ok": False,
            "symbol": sym,
            "source": "bursa_structure_rule",
            "reason": "Bursa Malaysia (.KL) does not list exchange-traded single-stock options. Select a US ticker/ETF (e.g. SPY, NVDA, AAPL) for Live V1 Surface.",
        }

    prov = provider if provider is not None else get_data_provider()
    first_chain = prov.get_option_chain(sym, expiry=front_expiry)
    source_used = str(first_chain.get("source") or getattr(prov, "last_source_used", "unknown"))
    fallback_notice = str(first_chain.get("fallback_notice") or getattr(prov, "last_fallback_notice", ""))

    exps = list(first_chain.get("expirations") or [])
    chosen_front = front_expiry or first_chain.get("expiry")
    chosen_back = back_expiry

    if exps and not front_expiry:
        f_pick, b_pick = _select_front_and_back_expiries(exps, as_of)
        if f_pick:
            chosen_front = f_pick
        if b_pick and not chosen_back:
            chosen_back = b_pick

    if not chosen_front:
        return {
            "ok": False,
            "symbol": sym,
            "source": source_used,
            "fallback_notice": fallback_notice,
            "reason": "No active option chain expirations returned by provider.",
        }

    # Fetch chosen front expiry if different from initial default
    if chosen_front != first_chain.get("expiry"):
        front_chain = prov.get_option_chain(sym, expiry=chosen_front)
        source_used = str(front_chain.get("source") or source_used)
        if front_chain.get("fallback_notice"):
            fallback_notice = str(front_chain["fallback_notice"])
    else:
        front_chain = first_chain

    try:
        dte1 = max((datetime.date.fromisoformat(str(chosen_front)[:10]) - as_of).days, 1)
    except Exception:
        dte1 = 30
    t1 = dte1 / 365.0

    slice_1 = extract_surface_slice_from_chain(
        front_chain.get("calls") or [],
        front_chain.get("puts") or [],
        spot=spot,
        t_years=t1,
        rf=rf,
        q_yield=q_yield,
    )
    if not slice_1["ok"]:
        return {
            "ok": False,
            "symbol": sym,
            "source": source_used,
            "fallback_notice": fallback_notice,
            "expiry_front": chosen_front,
            "reason": slice_1.get("reason", "Front-month option quotes filtered out."),
            "calls_stats": slice_1.get("calls_stats"),
            "puts_stats": slice_1.get("puts_stats"),
        }

    # Optional back-month expiry for Forward Volatility (T1 -> T2)
    slice_2: dict[str, Any] | None = None
    fwd_info: dict[str, Any] | None = None
    if chosen_back and chosen_back != chosen_front:
        back_chain = prov.get_option_chain(sym, expiry=chosen_back)
        try:
            dte2 = max((datetime.date.fromisoformat(str(chosen_back)[:10]) - as_of).days, dte1 + 1)
        except Exception:
            dte2 = dte1 + 60
        t2 = dte2 / 365.0
        s2 = extract_surface_slice_from_chain(
            back_chain.get("calls") or [],
            back_chain.get("puts") or [],
            spot=spot,
            t_years=t2,
            rf=rf,
            q_yield=q_yield,
        )
        if s2["ok"] and t2 > t1:
            slice_2 = s2
            fwd_info = compute_forward_volatility(slice_1["sigma_atm"], t1, s2["sigma_atm"], t2)

    # Standard Gamma-Vega decompositions for canonical RR & BF packages on front slice
    rr_decomp = decompose_surface_exposures(
        spot, t1, slice_1["sigma_put_25d"], slice_1["sigma_atm"], slice_1["sigma_call_25d"],
        u_put=-100.0, u_atm=0.0, u_call=100.0,
    )
    bf_decomp = decompose_surface_exposures(
        spot, t1, slice_1["sigma_put_25d"], slice_1["sigma_atm"], slice_1["sigma_call_25d"],
        u_put=50.0, u_atm=-100.0, u_call=50.0,
    )

    return {
        "ok": True,
        "symbol": sym,
        "as_of_date": as_of.isoformat(),
        "spot": float(spot),
        "source": source_used,
        "fallback_notice": fallback_notice,
        "expiry_front": str(chosen_front)[:10],
        "expiry_back": str(chosen_back)[:10] if (chosen_back and slice_2) else None,
        "dte_front": int(dte1),
        "t1": float(t1),
        "t2": float(slice_2["t_years"]) if slice_2 else None,
        "sigma_put_25d": slice_1["sigma_put_25d"],
        "sigma_atm": slice_1["sigma_atm"],
        "sigma_call_25d": slice_1["sigma_call_25d"],
        "level": slice_1["level"],
        "risk_reversal": slice_1["risk_reversal"],
        "butterfly": slice_1["butterfly"],
        "sigma_atm_back": slice_2["sigma_atm"] if slice_2 else None,
        "forward_vol_info": fwd_info,
        "rr_benchmark_decomp": rr_decomp,
        "bf_benchmark_decomp": bf_decomp,
        "calls_stats": slice_1["calls_stats"],
        "puts_stats": slice_1["puts_stats"],
    }


def save_vol_surface_snapshot(
    surface_res: dict[str, Any],
    snapshot_dir: Path | str | None = None,
) -> Path:
    """
    Persist a strictly credential-free daily volatility surface snapshot to local git-ignored cache.
    Explicitly whitelists ONLY numeric/market fields so NO API keys, tokens, or auth headers can ever
    touch disk.
    """
    if not surface_res or not surface_res.get("ok"):
        raise ValueError("Cannot persist failed or empty volatility surface result.")

    target_dir = Path(snapshot_dir) if snapshot_dir is not None else SNAPSHOT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    sym_safe = "".join(c for c in str(surface_res["symbol"]).upper() if c.isalnum() or c in ("-", "_"))
    date_str = str(surface_res.get("as_of_date") or datetime.date.today().isoformat())[:10]
    fwd = surface_res.get("forward_vol_info") or {}

    # Strict whitelist — ZERO credential, header, or session fields permitted
    record = {
        "symbol": str(surface_res["symbol"]).upper(),
        "as_of_date": date_str,
        "saved_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "data_source_type": "moomoo_rest" if "moomoo" in str(surface_res.get("source", "")).lower() else "public_yfinance",
        "spot": round(float(surface_res["spot"]), 4),
        "expiry_front": surface_res.get("expiry_front"),
        "expiry_back": surface_res.get("expiry_back"),
        "dte_front": int(surface_res.get("dte_front") or 0),
        "sigma_put_25d": round(float(surface_res["sigma_put_25d"]), 6),
        "sigma_atm": round(float(surface_res["sigma_atm"]), 6),
        "sigma_call_25d": round(float(surface_res["sigma_call_25d"]), 6),
        "level": round(float(surface_res["level"]), 6),
        "risk_reversal": round(float(surface_res["risk_reversal"]), 6),
        "butterfly": round(float(surface_res["butterfly"]), 6),
        "sigma_atm_back": round(float(surface_res["sigma_atm_back"]), 6) if surface_res.get("sigma_atm_back") is not None else None,
        "forward_vol": round(float(fwd["forward_vol"]), 6) if fwd.get("forward_vol") is not None else None,
        "calendar_inverted": bool(fwd.get("calendar_inverted", False)),
    }

    out_path = target_dir / f"{sym_safe}_{date_str}.json"
    out_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return out_path


def load_vol_surface_snapshots(
    symbol: str | None = None,
    snapshot_dir: Path | str | None = None,
) -> pd.DataFrame:
    """Load saved daily credential-free PIT volatility surface snapshots as a clean DataFrame."""
    target_dir = Path(snapshot_dir) if snapshot_dir is not None else SNAPSHOT_DIR
    if not target_dir.exists():
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    sym_filter = str(symbol).strip().upper() if symbol else None
    for jf in sorted(target_dir.glob("*.json")):
        try:
            rec = json.loads(jf.read_text(encoding="utf-8"))
            if sym_filter and str(rec.get("symbol", "")).upper() != sym_filter:
                continue
            rows.append(rec)
        except Exception:
            continue
    return pd.DataFrame(rows)
