"""
quant_lab/macro_regime.py — Phase 1 Macro Regime Monitor, Dual-Speed Risk Control & Beta/Alpha Attribution
===========================================================================================================
Absorbs:
- FinRL-Trading Dual-Speed Risk Control (Slow 26-week SPY trend + VIX level; Fast 3-day shock + cooldown)
- jackson-cmd/risk-aware-trading-agents (Declarative `riskaware.yaml`, Macro Event Countdown, Beta vs Alpha attribution)
Strictly Point-in-Time (zero look-ahead): all functions operate exclusively on slices `<= as_of_date`.
"""

from __future__ import annotations

import datetime
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import yaml

    _HAS_YAML = True
except Exception:
    yaml = None  # type: ignore[assignment]
    _HAS_YAML = False

DEFAULT_RISK_YAML_PATH = Path(__file__).resolve().parent / "riskaware.yaml"

_FALLBACK_RISK_CONFIG: dict[str, Any] = {
    "version": "1.0",
    "execution": {
        "rebalance_days": 21,
        "commission_bps": 5.0,
        "slippage_bps": 5.0,
        "rf_annual": 0.038,
        "lookback_days": 252,
        "min_history_days": 126,
    },
    "constraints": {
        "max_single_weight": 0.35,
        "min_cash_floor_risk_on": 0.00,
        "min_cash_floor_cautious": 0.25,
        "min_cash_floor_risk_off": 0.55,
    },
    "dual_speed_risk": {
        "slow_trend_window_days": 130,
        "vix_caution_threshold": 22.0,
        "vix_crisis_threshold": 30.0,
        "vix_extreme_threshold": 38.0,
        "exposure_risk_on": 1.00,
        "exposure_cautious": 0.70,
        "exposure_risk_off": 0.40,
        "fast_shock_window_days": 3,
        "fast_shock_spy_drop_pct": -0.045,
        "fast_shock_vix_spike_pct": 0.28,
        "fast_shock_exposure_cap": 0.45,
        "portfolio_trailing_dd_trigger": 0.12,
        "cooldown_days": 10,
        "cooldown_exposure_cap": 0.55,
    },
    "qubo": {
        "risk_aversion_q": 2.5,
        "num_reads": 120,
        "seed": 42,
    },
}


def load_risk_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load declarative hard risk control settings from `riskaware.yaml` with safe fallback."""
    cfg_path = Path(path) if path is not None else DEFAULT_RISK_YAML_PATH
    if _HAS_YAML and yaml is not None and cfg_path.exists():
        try:
            loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                return loaded
        except Exception:
            pass
    return dict(_FALLBACK_RISK_CONFIG)


# Scheduled High-Impact US Macro Calendar (FOMC Rate Decisions, CPI, Non-Farm Payrolls: 2025-2027)
_MACRO_EVENT_CALENDAR: list[tuple[str, str, str]] = [
    # 2026 Q4 - 2027 Q2 Scheduled Releases (FOMC, CPI, NFP)
    ("2026-12-04", "US NFP (Non-Farm Payrolls)", "HIGH"),
    ("2026-12-10", "US CPI Inflation Report", "HIGH"),
    ("2026-12-16", "FOMC Interest Rate Decision", "CRITICAL"),
    ("2027-01-08", "US NFP (Non-Farm Payrolls)", "HIGH"),
    ("2027-01-13", "US CPI Inflation Report", "HIGH"),
    ("2027-01-27", "FOMC Interest Rate Decision", "CRITICAL"),
    ("2027-02-05", "US NFP (Non-Farm Payrolls)", "HIGH"),
    ("2027-02-10", "US CPI Inflation Report", "HIGH"),
    ("2027-03-05", "US NFP (Non-Farm Payrolls)", "HIGH"),
    ("2027-03-10", "US CPI Inflation Report", "HIGH"),
    ("2027-03-17", "FOMC Interest Rate Decision", "CRITICAL"),
    ("2027-04-02", "US NFP (Non-Farm Payrolls)", "HIGH"),
    ("2027-04-14", "US CPI Inflation Report", "HIGH"),
    ("2027-04-28", "FOMC Interest Rate Decision", "CRITICAL"),
    ("2027-05-07", "US NFP (Non-Farm Payrolls)", "HIGH"),
    ("2027-05-12", "US CPI Inflation Report", "HIGH"),
    ("2027-06-04", "US NFP (Non-Farm Payrolls)", "HIGH"),
    ("2027-06-10", "US CPI Inflation Report", "HIGH"),
    ("2027-06-16", "FOMC Interest Rate Decision", "CRITICAL"),
]


def get_upcoming_macro_events(
    as_of_date: datetime.date | pd.Timestamp | None = None,
    limit: int = 6,
) -> list[dict[str, Any]]:
    """Return upcoming FOMC / CPI / NFP macro events with countdown days & risk warning flags."""
    if as_of_date is None:
        ref = datetime.date.today()
    elif isinstance(as_of_date, pd.Timestamp):
        ref = as_of_date.date()
    elif isinstance(as_of_date, datetime.datetime):
        ref = as_of_date.date()
    else:
        ref = as_of_date

    events: list[dict[str, Any]] = []
    for dt_str, name, impact in _MACRO_EVENT_CALENDAR:
        ev_date = datetime.date.fromisoformat(dt_str)
        delta_days = (ev_date - ref).days
        if delta_days >= 0:
            if delta_days <= 2:
                alert = "🚨 IMMINENT (<=2d: Tighten Risk)"
            elif delta_days <= 7:
                alert = "⚠️ THIS WEEK"
            else:
                alert = "📅 SCHEDULED"
            events.append({
                "Date": dt_str,
                "Event": name,
                "Impact": impact,
                "Days_Away": int(delta_days),
                "Status": alert,
            })

    # If ref date is beyond static calendar, synthesize next monthly NFP/CPI/FOMC cadence cleanly
    if not events:
        base_m = datetime.date(ref.year, ref.month, 1)
        for m_offset in range(1, 4):
            yr = base_m.year + (base_m.month - 1 + m_offset) // 12
            mo = (base_m.month - 1 + m_offset) % 12 + 1
            for day_num, ev_name, imp in ((5, "US NFP (Est.)", "HIGH"), (12, "US CPI (Est.)", "HIGH"), (18, "FOMC Meeting Window (Est.)", "CRITICAL")):
                ev_dt = datetime.date(yr, mo, day_num)
                dd = (ev_dt - ref).days
                if dd >= 0:
                    events.append({
                        "Date": ev_dt.isoformat(),
                        "Event": ev_name,
                        "Impact": imp,
                        "Days_Away": int(dd),
                        "Status": "⚠️ THIS WEEK" if dd <= 7 else "📅 SCHEDULED",
                    })
    events.sort(key=lambda x: x["Days_Away"])
    return events[: max(1, int(limit))]


def compute_macro_regime_snapshot(
    spy_close: pd.Series,
    vix_close: pd.Series | None = None,
    risk_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Strictly Point-in-Time Dual-Speed Macro Regime Classifier.
    Caller must pass ONLY series up to current date `t` (`spy_close.loc[:t]`, `vix_close.loc[:t]`).
    - Slow Regime: 26-week (130-day) SPY trend + VIX level
    - Fast Shock: 3-day acute SPY drawdown or 3-day VIX spike
    """
    cfg = (risk_cfg or load_risk_config()).get("dual_speed_risk", _FALLBACK_RISK_CONFIG["dual_speed_risk"])

    spy_s = pd.to_numeric(spy_close, errors="coerce").dropna()
    if len(spy_s) < 5:
        return {
            "slow_regime": "RISK_ON",
            "fast_shock": False,
            "combined_regime": "RISK_ON",
            "exposure_multiplier": 1.0,
            "spy_above_26w_ma": True,
            "spy_26w_dist_pct": 0.0,
            "spy_3d_ret_pct": 0.0,
            "vix_level": 18.0,
            "vix_3d_chg_pct": 0.0,
            "vix_percentile_1y": 50.0,
        }

    slow_win = int(cfg.get("slow_trend_window_days", 130))
    fast_win = int(cfg.get("fast_shock_window_days", 3))
    vix_caut = float(cfg.get("vix_caution_threshold", 22.0))
    vix_crisis = float(cfg.get("vix_crisis_threshold", 30.0))
    vix_extreme = float(cfg.get("vix_extreme_threshold", 38.0))
    fast_drop = float(cfg.get("fast_shock_spy_drop_pct", -0.045))
    fast_vix_spike = float(cfg.get("fast_shock_vix_spike_pct", 0.28))

    curr_spy = float(spy_s.iloc[-1])
    ma_26w = float(spy_s.iloc[-min(slow_win, len(spy_s)):].mean())
    spy_above_ma = curr_spy >= ma_26w
    spy_dist_pct = ((curr_spy / max(ma_26w, 1e-6)) - 1.0) * 100.0

    idx_fast = max(0, len(spy_s) - 1 - fast_win)
    spy_3d_ret = (curr_spy / max(float(spy_s.iloc[idx_fast]), 1e-6)) - 1.0

    if vix_close is not None and not pd.to_numeric(vix_close, errors="coerce").dropna().empty:
        vix_s = pd.to_numeric(vix_close, errors="coerce").dropna()
        vix_val = float(vix_s.iloc[-1])
        vix_idx_fast = max(0, len(vix_s) - 1 - fast_win)
        vix_3d_chg = (vix_val / max(float(vix_s.iloc[vix_idx_fast]), 1e-6)) - 1.0
        vix_1y = vix_s.iloc[-min(252, len(vix_s)):]
        vix_pctile = float((vix_1y <= vix_val).mean() * 100.0)
    else:
        # Synthesize realized-vol proxy when VIX series is absent
        rets = spy_s.pct_change().dropna()
        rv20 = float(rets.tail(20).std() * math.sqrt(252.0) * 100.0) if len(rets) >= 10 else 16.0
        vix_val = float(np.clip(rv20 * 1.15, 11.0, 65.0))
        vix_3d_chg = 0.0
        vix_pctile = 50.0

    # Slow Regime Decision (26-week trend + VIX level)
    if (not spy_above_ma and vix_val >= vix_crisis) or (vix_val >= vix_extreme):
        slow_regime = "RISK_OFF"
        exp_mult = float(cfg.get("exposure_risk_off", 0.40))
    elif (not spy_above_ma) or (vix_val >= vix_caut):
        slow_regime = "CAUTIOUS"
        exp_mult = float(cfg.get("exposure_cautious", 0.70))
    else:
        slow_regime = "RISK_ON"
        exp_mult = float(cfg.get("exposure_risk_on", 1.00))

    # Fast Shock Override (3-day acute drop or VIX spike)
    fast_shock = bool((spy_3d_ret <= fast_drop) or (vix_3d_chg >= fast_vix_spike and vix_val >= vix_caut))
    if fast_shock:
        exp_mult = min(exp_mult, float(cfg.get("fast_shock_exposure_cap", 0.45)))

    combined = "FAST_SHOCK_RISK_OFF" if fast_shock else slow_regime
    return {
        "slow_regime": slow_regime,
        "fast_shock": fast_shock,
        "combined_regime": combined,
        "exposure_multiplier": float(np.clip(exp_mult, 0.0, 1.0)),
        "spy_above_26w_ma": bool(spy_above_ma),
        "spy_26w_dist_pct": round(spy_dist_pct, 2),
        "spy_3d_ret_pct": round(spy_3d_ret * 100.0, 2),
        "vix_level": round(vix_val, 2),
        "vix_3d_chg_pct": round(vix_3d_chg * 100.0, 2),
        "vix_percentile_1y": round(vix_pctile, 1),
    }


def compute_beta_alpha_attribution(
    port_returns: pd.Series,
    bench_returns: pd.Series,
    rf_annual: float = 0.038,
) -> dict[str, float]:
    """
    CAPM / Jensen Beta vs Alpha Return Attribution:
        R_p - R_f = alpha_daily + beta * (R_m - R_f) + eps
    Decomposes total annualized return cleanly into:
        Annualized Return ~= Rf + Beta * (R_m - R_f) + Annualized_Alpha
    """
    aligned = pd.concat(
        [pd.to_numeric(port_returns, errors="coerce"), pd.to_numeric(bench_returns, errors="coerce")],
        axis=1,
        join="inner",
    ).dropna()

    if len(aligned) < 10:
        return {
            "beta": 0.0,
            "alpha_annual_pct": 0.0,
            "beta_return_contrib_pct": 0.0,
            "rf_contrib_pct": round(rf_annual * 100.0, 2),
            "r_squared": 0.0,
            "tracking_error_pct": 0.0,
            "information_ratio": 0.0,
        }

    rp = aligned.iloc[:, 0].values.astype(float)
    rm = aligned.iloc[:, 1].values.astype(float)
    rf_d = float(rf_annual) / 252.0

    ex_p = rp - rf_d
    ex_m = rm - rf_d

    var_m = float(np.var(ex_m, ddof=1))
    if var_m <= 1e-12:
        beta = 0.0
        alpha_d = float(np.mean(ex_p))
        r2 = 0.0
    else:
        cov_pm = float(np.cov(ex_p, ex_m, ddof=1)[0, 1])
        beta = cov_pm / var_m
        alpha_d = float(np.mean(ex_p) - beta * np.mean(ex_m))
        corr = float(np.corrcoef(ex_p, ex_m)[0, 1])
        r2 = float(np.clip(corr * corr, 0.0, 1.0)) if math.isfinite(corr) else 0.0

    alpha_ann = alpha_d * 252.0
    beta_contrib_ann = beta * float(np.mean(ex_m)) * 252.0
    active = rp - rm
    te_ann = float(np.std(active, ddof=1) * math.sqrt(252.0)) if len(active) >= 2 else 0.0
    ir = (float(np.mean(active)) * 252.0) / te_ann if te_ann > 1e-8 else 0.0

    return {
        "beta": round(float(beta), 3),
        "alpha_annual_pct": round(float(alpha_ann * 100.0), 2),
        "beta_return_contrib_pct": round(float(beta_contrib_ann * 100.0), 2),
        "rf_contrib_pct": round(float(rf_annual * 100.0), 2),
        "r_squared": round(float(r2), 3),
        "tracking_error_pct": round(float(te_ann * 100.0), 2),
        "information_ratio": round(float(ir), 2),
    }
