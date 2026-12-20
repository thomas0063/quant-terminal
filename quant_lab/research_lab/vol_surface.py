"""
quant_lab/research_lab/vol_surface.py — Phase 3 Module V1: Volatility Surface & CBOE Proxy Track
================================================================================================
Implements Euan Sinclair's relative-value volatility surface framework (ready for reuse in Phase 4):
1. Orthogonal 3-Factor Surface Decomposition (25D Put sigma_P, 50D ATM sigma_A, 25D Call sigma_C):
       L  = sigma_A
       RR = sigma_C - sigma_P
       BF = 0.5 * (sigma_P + sigma_C) - sigma_A
2. Forward Volatility with Total-Variance Monotonicity Guardrail:
       sigma_fwd^2 = (T_2 * sigma(T_2)^2 - T_1 * sigma(T_1)^2) / (T_2 - T_1)
   Flags calendar inversion (`T_2*sigma_2^2 < T_1*sigma_1^2`) cleanly without crashing.
3. Gamma-Vega Link & Surface Factor Exposure Decomposition (u_P, u_A, u_C in $ per 1% vol point):
       B_L = u_P + u_A + u_C,   B_RR = (u_C - u_P) / 2,   B_BF = u_P + u_C
       Gamma_k = (100 * u_k) / (S^2 * sigma_k * T),   Net Gamma = Gamma_P + Gamma_A + Gamma_C
4. Phase 3 Historical Proxy Track: strictly causal CBOE (^VIX, ^VIX3M, ^SKEW, ^VVIX) signals
   for zero-look-ahead risk overlay falsification in R_t.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def compute_surface_three_factors(
    sigma_put_25d: float,
    sigma_atm: float,
    sigma_call_25d: float,
) -> dict[str, float]:
    """Compute orthogonal Level (L), Risk Reversal / Skew (RR), and Butterfly / Curvature (BF)."""
    sp = float(sigma_put_25d)
    sa = float(sigma_atm)
    sc = float(sigma_call_25d)
    return {
        "level": sa,
        "risk_reversal": sc - sp,
        "butterfly": 0.5 * (sp + sc) - sa,
    }


def compute_forward_volatility(
    sigma_1: float,
    t1: float,
    sigma_2: float,
    t2: float,
) -> dict[str, Any]:
    """
    Compute exact forward volatility between T1 and T2 with total-variance monotonicity guardrail:
        sigma_fwd = sqrt( (T2 * sigma_2^2 - T1 * sigma_1^2) / (T2 - T1) )
    If T2 * sigma_2^2 < T1 * sigma_1^2 (calendar arbitrage / acute term inversion), returns
    `calendar_inverted=True` and `forward_vol=None` without raising an exception.
    """
    s1 = float(sigma_1)
    s2 = float(sigma_2)
    dt1 = float(t1)
    dt2 = float(t2)
    if dt1 <= 0.0 or dt2 <= dt1:
        raise ValueError(f"Invalid maturities: require 0 < t1 < t2, got t1={dt1}, t2={dt2}")

    tot_var_1 = dt1 * (s1 ** 2)
    tot_var_2 = dt2 * (s2 ** 2)
    var_diff = tot_var_2 - tot_var_1

    if var_diff < 0.0:
        return {
            "forward_vol": None,
            "forward_variance": var_diff / (dt2 - dt1),
            "calendar_inverted": True,
            "total_var_1": tot_var_1,
            "total_var_2": tot_var_2,
        }

    fwd_var = var_diff / (dt2 - dt1)
    return {
        "forward_vol": float(math.sqrt(max(fwd_var, 0.0))),
        "forward_variance": float(fwd_var),
        "calendar_inverted": False,
        "total_var_1": tot_var_1,
        "total_var_2": tot_var_2,
    }


def decompose_surface_exposures(
    spot: float,
    t_years: float,
    sigma_put_25d: float,
    sigma_atm: float,
    sigma_call_25d: float,
    u_put: float,
    u_atm: float,
    u_call: float,
) -> dict[str, float]:
    """
    Decompose option package signed Vega exposures (u_P, u_A, u_C in dollars per 1% vol point)
    into orthogonal surface factor sensitivities (B_L, B_RR, B_BF) and exact implied Net Gamma:
        nu_raw = 100 * u = S^2 * sigma * T * Gamma  =>  Gamma_k = (100 * u_k) / (S^2 * sigma_k * T)
    """
    S = float(spot)
    T = float(t_years)
    if S <= 0.0 or T <= 0.0:
        raise ValueError("Spot price and time-to-expiry must be strictly positive.")

    sp = max(float(sigma_put_25d), 1e-6)
    sa = max(float(sigma_atm), 1e-6)
    sc = max(float(sigma_call_25d), 1e-6)

    up = float(u_put)
    ua = float(u_atm)
    uc = float(u_call)

    b_level = up + ua + uc
    b_rr = 0.5 * (uc - up)
    b_bf = up + uc

    denom_base = (S ** 2) * T
    gamma_put = (100.0 * up) / (denom_base * sp)
    gamma_atm = (100.0 * ua) / (denom_base * sa)
    gamma_call = (100.0 * uc) / (denom_base * sc)
    net_gamma = gamma_put + gamma_atm + gamma_call

    return {
        "B_L": float(b_level),
        "B_RR": float(b_rr),
        "B_BF": float(b_bf),
        "gamma_put": float(gamma_put),
        "gamma_atm": float(gamma_atm),
        "gamma_call": float(gamma_call),
        "net_gamma": float(net_gamma),
    }


def compute_cboe_proxy_signals(
    vix_series: pd.Series,
    vix3m_series: pd.Series | None = None,
    skew_series: pd.Series | None = None,
    vvix_series: pd.Series | None = None,
    lookback: int = 252,
) -> pd.DataFrame:
    """
    Strictly causal (Point-in-Time, X <= t) CBOE historical volatility surface proxy signals:
    - `vix_term_ratio`: VIX / VIX3M (> 1.0 indicates short-end panic term inversion)
    - `fwd_vol_1m3m`: 1M -> 3M annualized forward volatility (with inversion guardrail)
    - `calendar_inverted`: True if VIX^2 * (1/12) > VIX3M^2 * (3/12) or VIX > VIX3M
    - `skew_pct`: causal 252D rolling percentile of CBOE ^SKEW (left-tail wing demand)
    - `vvix_pct`: causal 252D rolling percentile of CBOE ^VVIX (vol-of-vol stress)
    - `v1_stress_score`: composite [0, 1] implied tail stress score
    - `v1_exposure_cap`: causal risk exposure multiplier cap in [0.40, 1.00] for R_t testing
    """
    vix = pd.to_numeric(vix_series, errors="coerce").sort_index().ffill()
    idx = vix.index
    vix3m = pd.to_numeric(vix3m_series, errors="coerce").reindex(idx).ffill() if (vix3m_series is not None and not vix3m_series.empty) else pd.Series(np.nan, index=idx)
    skew = pd.to_numeric(skew_series, errors="coerce").reindex(idx).ffill() if (skew_series is not None and not skew_series.empty) else pd.Series(np.nan, index=idx)
    vvix = pd.to_numeric(vvix_series, errors="coerce").reindex(idx).ffill() if (vvix_series is not None and not vvix_series.empty) else pd.Series(np.nan, index=idx)

    term_ratio = (vix / vix3m.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)

    # Exact 1M -> 3M forward volatility with monotonicity guardrail
    fwd_vals = np.full(len(idx), np.nan, dtype=float)
    inv_flags = np.zeros(len(idx), dtype=bool)
    t1 = 1.0 / 12.0
    t2 = 3.0 / 12.0
    v1_arr = vix.values / 100.0
    v3_arr = vix3m.values / 100.0
    for i in range(len(idx)):
        s1 = v1_arr[i]
        s2 = v3_arr[i]
        if math.isfinite(s1) and math.isfinite(s2) and s1 > 0.0 and s2 > 0.0:
            res = compute_forward_volatility(s1, t1, s2, t2)
            inv_flags[i] = bool(res["calendar_inverted"] or (s1 > s2))
            if res["forward_vol"] is not None:
                fwd_vals[i] = res["forward_vol"] * 100.0

    # Strictly causal rolling percentiles (rank of current value within trailing `lookback` window)
    def _causal_roll_pct(s: pd.Series) -> pd.Series:
        vals = s.values.astype(float)
        out = np.full(len(vals), np.nan, dtype=float)
        for i in range(len(vals)):
            if not math.isfinite(vals[i]):
                continue
            lo = max(0, i - lookback + 1)
            win = vals[lo : i + 1]
            win = win[np.isfinite(win)]
            if len(win) >= 20:
                out[i] = float(np.mean(win <= vals[i]))
        return pd.Series(out, index=s.index)

    skew_pct = _causal_roll_pct(skew)
    vvix_pct = _causal_roll_pct(vvix)

    # Composite implied tail stress score in [0, 1]
    term_stress = np.clip((term_ratio.fillna(0.90).values - 0.90) / 0.20, 0.0, 1.0)
    vvix_stress = np.clip((vvix_pct.fillna(0.50).values - 0.65) / 0.35, 0.0, 1.0)
    skew_stress = np.clip((skew_pct.fillna(0.50).values - 0.75) / 0.25, 0.0, 1.0)
    stress_score = np.clip(0.50 * term_stress + 0.35 * vvix_stress + 0.15 * skew_stress, 0.0, 1.0)

    # Causal exposure cap for R_t overlay testing:
    # Normal contango & calm VVIX -> 1.00; term inversion or extreme VVIX/SKEW -> scales down to 0.40
    exp_cap = np.where(
        (term_ratio.fillna(0.90).values >= 1.02) | (stress_score >= 0.75),
        0.45,
        np.where(
            (term_ratio.fillna(0.90).values >= 0.96) | (stress_score >= 0.45),
            0.70,
            1.00,
        ),
    )

    return pd.DataFrame(
        {
            "vix": vix.values,
            "vix3m": vix3m.values,
            "skew": skew.values,
            "vvix": vvix.values,
            "vix_term_ratio": term_ratio.values,
            "fwd_vol_1m3m": fwd_vals,
            "calendar_inverted": inv_flags,
            "skew_pct": skew_pct.values,
            "vvix_pct": vvix_pct.values,
            "v1_stress_score": stress_score,
            "v1_exposure_cap": exp_cap,
        },
        index=idx,
    )
