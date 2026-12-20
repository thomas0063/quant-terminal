"""
quant_lab/pipeline.py — Phase 1 FinRL-Trading 4-Layer Pluggable Weight Pipeline & Walk-Forward Arena
====================================================================================================
Implements:
1. Sole Contract Four-Layer Pipeline:
       w_t = R_t( T_t( A_t( S_t( X_{<=t} ) ) ) )
   - S_t: Point-in-Time Selection & Parameter Estimation Layer (Ledoit-Wolf covariance + shrunk momentum)
   - A_t: Pluggable Allocation Layer (QUBO, 1/N Equal Weight, Shrunk Markowitz, Risk Parity, HRP, SPY)
   - T_t: Point-in-Time Timing Layer (Individual asset trend tilt)
   - R_t: Dual-Speed Risk Overlay Layer (26W SPY trend + VIX + 3D Fast Shock + Trailing DD Cooldown + Caps)
2. Mandatory 3-Cutoff Random Future Perturbation Zero-Look-Ahead Self-Check (strict max_diff == 0.0)
3. Strict IS / OOS Walk-Forward Arena with real commission + slippage deduction, Beta/Alpha attribution,
   survivorship-bias disclosure, and honest `PROMOTE / KILL` verdicts against BOTH `1/N` and `SPY`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from quant_lab.macro_regime import (
    compute_beta_alpha_attribution,
    compute_macro_regime_snapshot,
    load_risk_config,
)
from quant_lab.optimizers import (
    estimate_ledoit_wolf_cov,
    solve_equal_weight,
    solve_hrp,
    solve_qubo_portfolio,
    solve_risk_parity,
    solve_shrunk_markowitz,
)

# Primary Arena: Survivor-Bias-Free Cross-Asset ETF Universe
ETF_CROSS_ASSET_UNIVERSE: list[str] = [
    "SPY", "QQQ", "IWM", "EFA", "EEM",
    "TLT", "IEF", "GLD", "DBC", "VNQ", "SHY",
]

# Secondary Arena: US Selected Blue-Chip Stock Pool (EXPLICIT SURVIVORSHIP BIAS DISCLOSURE REQUIRED)
US_SELECTED_STOCK_UNIVERSE: list[str] = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META",
    "JPM", "LLY", "UNH", "XOM", "COST", "CAT",
]

ARENA_STRATEGIES: list[tuple[str, str]] = [
    ("qubo", "⚛️ QUBO Simulated Annealing (Q1)"),
    ("shrunk_markowitz", "📐 Shrunk Markowitz (Ledoit-Wolf)"),
    ("risk_parity", "⚖️ Risk Parity (ERC)"),
    ("hrp", "🌳 Hierarchical Risk Parity (HRP)"),
    ("equal_weight", "🪞 Naive Equal Weight (1/N)"),
    ("spy_benchmark", "📈 SPY Buy & Hold Benchmark"),
]

ARENA_STRATEGIES_WITH_L1: list[tuple[str, str]] = [
    ("qubo", "⚛️ QUBO Simulated Annealing (Q1)"),
    ("qubo_l1", "⚛️ QUBO-L1 Turnover-Penalized (Q1-L1)"),
    ("shrunk_markowitz", "📐 Shrunk Markowitz (Ledoit-Wolf)"),
    ("risk_parity", "⚖️ Risk Parity (ERC)"),
    ("hrp", "🌳 Hierarchical Risk Parity (HRP)"),
    ("equal_weight", "🪞 Naive Equal Weight (1/N)"),
    ("spy_benchmark", "📈 SPY Buy & Hold Benchmark"),
]


@dataclass
class SelectionOutput:
    symbols: list[str]
    mu: np.ndarray
    cov: np.ndarray
    returns_window: pd.DataFrame


class SelectionLayer:
    """Layer 1 (S_t): Strictly Point-in-Time universe feature & parameter estimation (X <= t)."""

    def __init__(self, lookback_days: int = 252, rf_annual: float = 0.038) -> None:
        self.lookback_days = int(lookback_days)
        self.rf_annual = float(rf_annual)

    def run(self, prices_le_t: pd.DataFrame) -> SelectionOutput:
        symbols = list(prices_le_t.columns)
        sub_p = prices_le_t.iloc[-min(self.lookback_days + 1, len(prices_le_t)):]
        rets = sub_p.pct_change().replace([np.inf, -np.inf], np.nan).dropna(how="all").fillna(0.0)
        cov = estimate_ledoit_wolf_cov(rets, annualize=252.0)

        # Point-in-Time expected return estimate: empirical Bayes shrinkage of multi-horizon momentum
        n = len(symbols)
        mu_raw = np.zeros(n, dtype=float)
        for i, sym in enumerate(symbols):
            s = sub_p[sym].dropna()
            if len(s) >= 126:
                r6m = (float(s.iloc[-1]) / max(float(s.iloc[-126]), 1e-6) - 1.0) * 2.0
                r3m = (float(s.iloc[-1]) / max(float(s.iloc[-63]), 1e-6) - 1.0) * 4.0
                r12m = (float(s.iloc[-1]) / max(float(s.iloc[0]), 1e-6) - 1.0) * (252.0 / max(len(s) - 1, 1))
                est = 0.45 * r6m + 0.30 * r12m + 0.25 * r3m
            elif len(s) >= 21:
                est = (float(s.iloc[-1]) / max(float(s.iloc[0]), 1e-6) - 1.0) * (252.0 / max(len(s) - 1, 1))
            else:
                est = self.rf_annual
            mu_raw[i] = float(np.clip(est, -0.35, 0.55))

        # Shrink expected return 40% toward cross-sectional grand mean (James-Stein style anti-overfit)
        grand_mean = float(np.mean(mu_raw)) if n > 0 else self.rf_annual
        mu_shrunk = 0.60 * mu_raw + 0.40 * grand_mean
        return SelectionOutput(symbols=symbols, mu=mu_shrunk, cov=cov, returns_window=rets)


class AllocationLayer:
    """Layer 2 (A_t): Pluggable portfolio weight optimizer producing unit-simplex risky weights."""

    def __init__(
        self,
        strategy_key: str,
        rf_annual: float = 0.038,
        max_single_weight: float = 0.35,
        qubo_risk_aversion: float = 2.5,
        qubo_num_reads: int = 80,
        qubo_backend: str = "auto",
        qubo_seed: int = 42,
        qubo_turnover_gamma: float = 0.12,
    ) -> None:
        self.strategy_key = str(strategy_key)
        self.rf_annual = float(rf_annual)
        self.max_single_weight = float(max_single_weight)
        self.qubo_risk_aversion = float(qubo_risk_aversion)
        self.qubo_num_reads = int(qubo_num_reads)
        self.qubo_backend = str(qubo_backend)
        self.qubo_seed = int(qubo_seed)
        self.qubo_turnover_gamma = float(qubo_turnover_gamma)
        self.prev_binary_x: np.ndarray | None = None
        self.last_backend_used: str = self.strategy_key

    def run(self, sel: SelectionOutput, step_seed_offset: int = 0) -> np.ndarray:
        n = len(sel.symbols)
        if n == 0:
            return np.array([], dtype=float)

        if self.strategy_key == "equal_weight":
            self.last_backend_used = "naive_1_over_n"
            return solve_equal_weight(n)

        if self.strategy_key == "spy_benchmark":
            self.last_backend_used = "spy_benchmark"
            w = np.zeros(n, dtype=float)
            if "SPY" in sel.symbols:
                w[sel.symbols.index("SPY")] = 1.0
            else:
                w[:] = 1.0 / float(n)
            return w

        if self.strategy_key in ("qubo", "qubo_l1"):
            budget_k = max(4, int(round(n * 0.50)))
            use_gamma = self.qubo_turnover_gamma if self.strategy_key == "qubo_l1" else 0.0
            prev_x = self.prev_binary_x if (self.strategy_key == "qubo_l1" and self.prev_binary_x is not None) else None
            res = solve_qubo_portfolio(
                sel.mu,
                sel.cov,
                budget_k=budget_k,
                risk_aversion=self.qubo_risk_aversion,
                max_weight=self.max_single_weight,
                backend=self.qubo_backend,
                num_reads=self.qubo_num_reads,
                seed=self.qubo_seed + step_seed_offset,
                prev_binary_x=prev_x,
                turnover_gamma=use_gamma,
            )
            self.prev_binary_x = np.asarray(res["binary_x"], dtype=int).copy()
            self.last_backend_used = str(res.get("backend_used", "qubo")) + ("_l1" if self.strategy_key == "qubo_l1" else "")
            return np.asarray(res["weights"], dtype=float)

        if self.strategy_key == "shrunk_markowitz":
            self.last_backend_used = "ledoit_wolf_slsqp"
            return solve_shrunk_markowitz(
                sel.mu,
                sel.cov,
                rf=self.rf_annual,
                max_weight=self.max_single_weight,
                risk_aversion=self.qubo_risk_aversion,
            )

        if self.strategy_key == "risk_parity":
            self.last_backend_used = "erc_slsqp"
            return solve_risk_parity(sel.cov, max_weight=self.max_single_weight)

        if self.strategy_key == "hrp":
            self.last_backend_used = "hrp_recursive_bisection"
            return solve_hrp(sel.cov, max_weight=self.max_single_weight)

        raise ValueError(f"Unknown strategy_key: {self.strategy_key}")


class TimingLayer:
    """
    Layer 3 (T_t): Strictly Point-in-Time individual asset trend timing filter.
    Pure benchmarks (`equal_weight`, `spy_benchmark`) pass through completely unmodified.
    """

    def __init__(self, strategy_key: str, trend_window: int = 130, enabled: bool = True) -> None:
        self.strategy_key = str(strategy_key)
        self.trend_window = int(trend_window)
        self.enabled = bool(enabled)

    def run(self, w_alloc: np.ndarray, prices_le_t: pd.DataFrame) -> np.ndarray:
        w = np.asarray(w_alloc, dtype=float).copy()
        if not self.enabled or self.strategy_key in ("equal_weight", "spy_benchmark") or len(w) == 0:
            return w

        for i, sym in enumerate(prices_le_t.columns):
            if w[i] <= 1e-8:
                continue
            s = prices_le_t[sym].dropna()
            if len(s) >= 20:
                ma = float(s.iloc[-min(self.trend_window, len(s)):].mean())
                curr = float(s.iloc[-1])
                if curr < ma * 0.98:
                    # Trim downtrending asset weight by 25% -> parks remainder in cash sleeve
                    w[i] *= 0.75
        return w


class RiskOverlayLayer:
    """
    Layer 4 (R_t): Declarative `riskaware.yaml` Dual-Speed Risk Control & Weight Cap Overlay.
    Pure benchmarks (`equal_weight`, `spy_benchmark`) pass through unmodified so they remain
    true unedited benchmarks.
    """

    def __init__(self, strategy_key: str, risk_cfg: dict[str, Any] | None = None, enabled: bool = True) -> None:
        self.strategy_key = str(strategy_key)
        self.risk_cfg = risk_cfg or load_risk_config()
        self.enabled = bool(enabled)
        self.cooldown_remaining: int = 0

    def reset(self) -> None:
        self.cooldown_remaining = 0

    def run(
        self,
        w_timed: np.ndarray,
        spy_le_t: pd.Series,
        vix_le_t: pd.Series | None,
        equity_le_t: list[float],
    ) -> tuple[np.ndarray, float, dict[str, Any]]:
        w = np.asarray(w_timed, dtype=float).copy()
        if not self.enabled or self.strategy_key in ("equal_weight", "spy_benchmark") or len(w) == 0:
            gross = float(np.clip(np.sum(w), 0.0, 1.0))
            return w, max(0.0, 1.0 - gross), {"combined_regime": "BENCHMARK_PASSTHROUGH", "exposure_multiplier": 1.0}

        cons = self.risk_cfg.get("constraints", {})
        ds = self.risk_cfg.get("dual_speed_risk", {})
        max_w = float(cons.get("max_single_weight", 0.35))

        # Enforce hard single-asset weight cap
        w = np.clip(w, 0.0, max_w)

        # Dual-Speed Macro Regime (Slow 26W SPY + VIX; Fast 3D Shock)
        snap = compute_macro_regime_snapshot(spy_le_t, vix_le_t, risk_cfg=self.risk_cfg)
        exp_mult = float(snap["exposure_multiplier"])

        # Portfolio Trailing Drawdown Cooldown Check (strictly using equity <= t)
        if len(equity_le_t) >= 5:
            peak = float(max(equity_le_t))
            curr = float(equity_le_t[-1])
            dd = (peak - curr) / max(peak, 1e-6)
            dd_trig = float(ds.get("portfolio_trailing_dd_trigger", 0.12))
            if dd >= dd_trig and self.cooldown_remaining == 0:
                self.cooldown_remaining = int(ds.get("cooldown_days", 10))

        if self.cooldown_remaining > 0:
            exp_mult = min(exp_mult, float(ds.get("cooldown_exposure_cap", 0.55)))
            self.cooldown_remaining -= 1
            snap["cooldown_active"] = True
        else:
            snap["cooldown_active"] = False

        gross_now = float(np.sum(w))
        if gross_now > exp_mult and gross_now > 1e-8:
            w = w * (exp_mult / gross_now)

        cash_w = max(0.0, 1.0 - float(np.sum(w)))
        snap["effective_exposure"] = round(float(np.sum(w)), 4)
        return w, cash_w, snap


def _compute_perf_metrics(
    equity_series: pd.Series,
    bench_returns: pd.Series,
    turnover_series: pd.Series,
    cost_series: pd.Series,
    rf_annual: float = 0.038,
) -> dict[str, Any]:
    s = equity_series.dropna()
    if len(s) < 5:
        return {
            "final_equity": float(s.iloc[-1]) if len(s) else 100000.0,
            "total_return_pct": 0.0,
            "cagr_pct": 0.0,
            "vol_pct": 0.0,
            "max_dd_pct": 0.0,
            "sharpe": 0.0,
            "calmar": 0.0,
            "annual_turnover_pct": 0.0,
            "total_cost_drag_pct": 0.0,
            "beta": 0.0,
            "alpha_annual_pct": 0.0,
            "beta_return_contrib_pct": 0.0,
            "r_squared": 0.0,
        }

    rets = s.pct_change().dropna()
    n_days = max(len(rets), 1)
    years = max(n_days / 252.0, 1.0 / 252.0)

    start_val = float(s.iloc[0])
    end_val = float(s.iloc[-1])
    tot_ret = (end_val / max(start_val, 1e-6)) - 1.0
    cagr = (end_val / max(start_val, 1e-6)) ** (1.0 / years) - 1.0 if end_val > 0 else -1.0
    vol = float(rets.std(ddof=1) * math.sqrt(252.0)) if len(rets) >= 2 else 0.0
    sharpe = (cagr - rf_annual) / vol if vol > 1e-6 else 0.0

    roll_max = s.cummax()
    dd = (s - roll_max) / roll_max.replace(0, np.nan)
    mdd = float(abs(dd.min())) if not dd.dropna().empty else 0.0
    calmar = cagr / mdd if mdd > 1e-5 else 0.0

    # Annualized one-way turnover & cost drag
    sub_turn = turnover_series.reindex(s.index).fillna(0.0)
    sub_cost = cost_series.reindex(s.index).fillna(0.0)
    ann_turnover = (float(sub_turn.sum()) / years) * 100.0
    tot_cost_drag = float(sub_cost.sum()) * 100.0

    attr = compute_beta_alpha_attribution(rets, bench_returns.reindex(rets.index), rf_annual=rf_annual)

    return {
        "final_equity": round(end_val, 2),
        "total_return_pct": round(tot_ret * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "vol_pct": round(vol * 100.0, 2),
        "max_dd_pct": round(mdd * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "calmar": round(calmar, 3),
        "annual_turnover_pct": round(ann_turnover, 1),
        "total_cost_drag_pct": round(tot_cost_drag, 2),
        "beta": attr["beta"],
        "alpha_annual_pct": attr["alpha_annual_pct"],
        "beta_return_contrib_pct": attr["beta_return_contrib_pct"],
        "r_squared": attr["r_squared"],
    }


def run_single_strategy_pipeline(
    prices_df: pd.DataFrame,
    strategy_key: str,
    spy_series: pd.Series | None = None,
    vix_series: pd.Series | None = None,
    risk_cfg: dict[str, Any] | None = None,
    initial_cash: float = 100000.0,
    enable_timing_overlay: bool = True,
    enable_risk_overlay: bool = True,
    qubo_backend: str = "auto",
    qubo_turnover_gamma: float | None = None,
    custom_timing_fn: Any | None = None,
    custom_risk_cap_fn: Any | None = None,
) -> dict[str, Any]:
    """
    Execute the strictly Point-in-Time 4-layer weight pipeline `w_t = R_t(T_t(A_t(S_t(X_{<=t}))))`
    day-by-day over `prices_df` with exact turnover & transaction cost accounting.
    """
    cfg = risk_cfg or load_risk_config()
    ex = cfg.get("execution", {})
    cons = cfg.get("constraints", {})
    q_cfg = cfg.get("qubo", {})

    rebal_days = int(ex.get("rebalance_days", 21))
    cost_rate = (float(ex.get("commission_bps", 5.0)) + float(ex.get("slippage_bps", 5.0))) / 10000.0
    rf_annual = float(ex.get("rf_annual", 0.038))
    rf_daily = rf_annual / 252.0
    lookback_days = int(ex.get("lookback_days", 252))
    min_hist = int(ex.get("min_history_days", 126))
    max_w = float(cons.get("max_single_weight", 0.35))

    clean_p = prices_df.sort_index().ffill().dropna(how="any")
    if len(clean_p) <= min_hist + 5:
        raise ValueError(f"Insufficient aligned price history: {len(clean_p)} rows (need > {min_hist + 5}).")

    dates = clean_p.index
    symbols = list(clean_p.columns)
    n_assets = len(symbols)
    n_days = len(dates)

    if spy_series is not None and not spy_series.empty:
        spy_aligned = spy_series.reindex(dates).ffill().bfill()
    elif "SPY" in clean_p.columns:
        spy_aligned = clean_p["SPY"]
    else:
        spy_aligned = clean_p.mean(axis=1)

    vix_aligned = vix_series.reindex(dates).ffill().bfill() if (vix_series is not None and not vix_series.empty) else None

    # Special clean path if strategy is SPY benchmark and SPY is NOT in prices_df (e.g. stock-only pool)
    if strategy_key == "spy_benchmark" and "SPY" not in symbols:
        eq_vals = [float(initial_cash)]
        spy_rets = spy_aligned.pct_change().fillna(0.0).values
        for d in range(min_hist + 1, n_days):
            eq_vals.append(eq_vals[-1] * (1.0 + float(spy_rets[d])))
        test_dates = dates[min_hist:]
        eq_s = pd.Series(eq_vals, index=test_dates, name="SPY")
        w_df = pd.DataFrame(0.0, index=test_dates, columns=symbols + ["CASH"])
        return {
            "strategy_key": strategy_key,
            "equity": eq_s,
            "weights": w_df,
            "turnover": pd.Series(0.0, index=test_dates),
            "costs": pd.Series(0.0, index=test_dates),
            "backend_used": "spy_external_benchmark",
            "regime_log": [],
        }

    sel_layer = SelectionLayer(lookback_days=lookback_days, rf_annual=rf_annual)
    alloc_layer = AllocationLayer(
        strategy_key=strategy_key,
        rf_annual=rf_annual,
        max_single_weight=max_w,
        qubo_risk_aversion=float(q_cfg.get("risk_aversion_q", 2.5)),
        qubo_num_reads=int(q_cfg.get("num_reads", 80)),
        qubo_backend=qubo_backend,
        qubo_seed=int(q_cfg.get("seed", 42)),
        qubo_turnover_gamma=float(q_cfg.get("turnover_gamma", 0.12)) if qubo_turnover_gamma is None else float(qubo_turnover_gamma),
    )
    timing_layer = TimingLayer(
        strategy_key=strategy_key,
        trend_window=int(cfg.get("dual_speed_risk", {}).get("slow_trend_window_days", 130)),
        enabled=enable_timing_overlay,
    )
    risk_layer = RiskOverlayLayer(strategy_key=strategy_key, risk_cfg=cfg, enabled=enable_risk_overlay)
    risk_layer.reset()

    asset_rets = clean_p.pct_change().fillna(0.0).values
    test_dates = dates[min_hist:]
    n_test = len(test_dates)

    weights_hist = np.zeros((n_test, n_assets + 1), dtype=float)
    equity_hist: list[float] = [float(initial_cash)]
    turnover_arr = np.zeros(n_test, dtype=float)
    cost_arr = np.zeros(n_test, dtype=float)
    regime_log: list[dict[str, Any]] = []

    curr_w = np.zeros(n_assets, dtype=float)
    curr_cash = 1.0
    step_counter = 0

    for k in range(n_test):
        d_idx = min_hist + k
        # 1) Mark-to-market daily return from d_idx-1 -> d_idx using weights decided at d_idx-1 (strictly zero look-ahead)
        if k > 0:
            r_vec = asset_rets[d_idx]
            port_r = float(np.dot(curr_w, r_vec)) + curr_cash * rf_daily
            new_eq = max(1.0, equity_hist[-1] * (1.0 + port_r))
            equity_hist.append(new_eq)
            # Drift weights naturally based on realized returns up to close d_idx
            asset_vals = curr_w * (1.0 + r_vec)
            cash_val = curr_cash * (1.0 + rf_daily)
            tot_val = max(float(np.sum(asset_vals)) + cash_val, 1e-12)
            curr_w = asset_vals / tot_val
            curr_cash = cash_val / tot_val

        # 2) Decide target weights at close d_idx using STRICTLY data <= d_idx (takes effect on d_idx -> d_idx+1)
        is_rebal = (k % rebal_days == 0)
        if is_rebal:
            prices_le_t = clean_p.iloc[: d_idx + 1]
            spy_le_t = spy_aligned.iloc[: d_idx + 1]
            vix_le_t = vix_aligned.iloc[: d_idx + 1] if vix_aligned is not None else None

            sel_out = sel_layer.run(prices_le_t)
            w_alloc = alloc_layer.run(sel_out, step_seed_offset=step_counter)
            w_timed = timing_layer.run(w_alloc, prices_le_t)
            if callable(custom_timing_fn) and strategy_key not in ("equal_weight", "spy_benchmark"):
                w_timed = np.asarray(custom_timing_fn(w_timed, prices_le_t, dates[d_idx]), dtype=float)
            w_final, cash_final, snap = risk_layer.run(w_timed, spy_le_t, vix_le_t, equity_hist)
            if callable(custom_risk_cap_fn) and strategy_key not in ("equal_weight", "spy_benchmark"):
                extra_cap = float(np.clip(custom_risk_cap_fn(dates[d_idx], prices_le_t, spy_le_t, vix_le_t), 0.10, 1.0))
                gross_now = float(np.sum(w_final))
                if gross_now > extra_cap and gross_now > 1e-8:
                    w_final = w_final * (extra_cap / gross_now)
                    cash_final = max(0.0, 1.0 - float(np.sum(w_final)))
                    snap["custom_risk_cap"] = round(extra_cap, 4)

            # Calculate real turnover & deduct transaction cost (commission + slippage)
            # Initial deployment at k==0 incurs one-way entry cost; subsequent rebalances pay full delta turnover
            turn = float(np.sum(np.abs(w_final - curr_w)))
            if strategy_key == "spy_benchmark" and k == 0:
                turn = 1.0
            tx_cost_frac = turn * cost_rate
            equity_hist[-1] = max(1.0, equity_hist[-1] * (1.0 - tx_cost_frac))

            turnover_arr[k] = turn
            cost_arr[k] = tx_cost_frac
            curr_w = w_final
            curr_cash = cash_final
            step_counter += 1
            regime_log.append({"date": str(dates[d_idx].date()), **snap})

        weights_hist[k, :n_assets] = curr_w
        weights_hist[k, n_assets] = curr_cash

    eq_series = pd.Series(equity_hist, index=test_dates, name=strategy_key)
    w_df = pd.DataFrame(weights_hist, index=test_dates, columns=symbols + ["CASH"])
    return {
        "strategy_key": strategy_key,
        "equity": eq_series,
        "weights": w_df,
        "turnover": pd.Series(turnover_arr, index=test_dates),
        "costs": pd.Series(cost_arr, index=test_dates),
        "backend_used": alloc_layer.last_backend_used,
        "regime_log": regime_log,
    }


def run_zero_lookahead_perturbation_check(
    prices_df: pd.DataFrame,
    spy_series: pd.Series | None = None,
    vix_series: pd.Series | None = None,
    strategies: list[str] | None = None,
    risk_cfg: dict[str, Any] | None = None,
    seed: int = 2026,
) -> dict[str, Any]:
    """
    Mandatory 3-Cutoff Random Future Perturbation Zero-Look-Ahead Self-Check:
    At 3 distinct interior cutoff timestamps (t_1, t_2, t_3), randomly shocks ALL future
    prices & VIX strictly after t_k (`idx > c_idx`) by huge +/-35% lognormal perturbations,
    re-runs the entire 4-layer pipeline, and verifies:
        max(|W_orig[:t_k] - W_pert[:t_k]|) == 0.0  AND  max(|Eq_orig[:t_k] - Eq_pert[:t_k]|) == 0.0
    """
    cfg = risk_cfg or load_risk_config()
    min_hist = int(cfg.get("execution", {}).get("min_history_days", 126))
    clean_p = prices_df.sort_index().ffill().dropna(how="any")
    n_total = len(clean_p)
    n_test = n_total - min_hist
    if n_test < 90:
        raise ValueError("Need at least 90 test days after warmup for 3-cutoff look-ahead check.")

    test_strats = strategies or ["qubo", "shrunk_markowitz", "risk_parity", "hrp", "equal_weight", "spy_benchmark"]
    # 3 distinct interior cutoffs inside the test window
    rel_cutoffs = [int(n_test * 0.30), int(n_test * 0.55), int(n_test * 0.80)]

    # Run baseline once on original unperturbed data
    baseline_runs = {
        sk: run_single_strategy_pipeline(
            clean_p, sk, spy_series=spy_series, vix_series=vix_series, risk_cfg=cfg, qubo_backend="auto"
        )
        for sk in test_strats
    }

    rng = np.random.default_rng(seed)
    cutoff_reports: list[dict[str, Any]] = []
    global_max_weight_diff = 0.0
    global_max_eq_diff = 0.0

    for c_num, k_cut in enumerate(rel_cutoffs, start=1):
        abs_cut = min_hist + k_cut
        cut_date = str(clean_p.index[abs_cut].date())

        # Perturb strictly AFTER abs_cut (indices abs_cut + 1 .. end)
        pert_p = clean_p.copy()
        n_future = n_total - (abs_cut + 1)
        shocks = np.exp(rng.normal(0.0, 0.25, size=(n_future, clean_p.shape[1])))
        pert_p.iloc[abs_cut + 1 :] = pert_p.iloc[abs_cut + 1 :].values * shocks

        pert_spy = None
        if spy_series is not None and not spy_series.empty:
            pert_spy = spy_series.reindex(clean_p.index).ffill().bfill().copy()
            pert_spy.iloc[abs_cut + 1 :] = pert_spy.iloc[abs_cut + 1 :].values * np.exp(rng.normal(0.0, 0.25, size=n_future))

        pert_vix = None
        if vix_series is not None and not vix_series.empty:
            pert_vix = vix_series.reindex(clean_p.index).ffill().bfill().copy()
            pert_vix.iloc[abs_cut + 1 :] = np.clip(
                pert_vix.iloc[abs_cut + 1 :].values * np.exp(rng.normal(0.0, 0.35, size=n_future)), 8.0, 90.0
            )

        cut_max_w = 0.0
        cut_max_eq = 0.0
        for sk in test_strats:
            p_run = run_single_strategy_pipeline(
                pert_p, sk, spy_series=pert_spy, vix_series=pert_vix, risk_cfg=cfg, qubo_backend="auto"
            )
            b_run = baseline_runs[sk]
            # Compare everything up to and including cutoff index k_cut
            w_diff = float(np.max(np.abs(b_run["weights"].iloc[: k_cut + 1].values - p_run["weights"].iloc[: k_cut + 1].values)))
            e_diff = float(np.max(np.abs(b_run["equity"].iloc[: k_cut + 1].values - p_run["equity"].iloc[: k_cut + 1].values)))
            cut_max_w = max(cut_max_w, w_diff)
            cut_max_eq = max(cut_max_eq, e_diff)

        global_max_weight_diff = max(global_max_weight_diff, cut_max_w)
        global_max_eq_diff = max(global_max_eq_diff, cut_max_eq)
        cutoff_reports.append({
            "cutoff_id": c_num,
            "cutoff_date": cut_date,
            "test_day_index": int(k_cut),
            "max_weight_diff": cut_max_w,
            "max_equity_diff": cut_max_eq,
            "passed": bool(cut_max_w == 0.0 and cut_max_eq == 0.0),
        })

    all_passed = all(r["passed"] for r in cutoff_reports)
    return {
        "passed": all_passed,
        "strategies_checked": test_strats,
        "cutoffs": cutoff_reports,
        "global_max_weight_diff": global_max_weight_diff,
        "global_max_equity_diff": global_max_eq_diff,
    }


def run_walk_forward_arena(
    prices_df: pd.DataFrame,
    spy_series: pd.Series | None = None,
    vix_series: pd.Series | None = None,
    universe_name: str = "Cross-Asset ETF Pool (Survivor-Bias-Free)",
    has_survivorship_bias: bool = False,
    oos_split_date: str = "2023-01-01",
    risk_cfg: dict[str, Any] | None = None,
    initial_cash: float = 100000.0,
    qubo_backend: str = "auto",
    include_qubo_l1: bool = False,
    enable_timing_overlay: bool = True,
    enable_risk_overlay: bool = True,
    qubo_turnover_gamma: float | None = None,
) -> dict[str, Any]:
    """
    Run the 6- or 7-Strategy Walk-Forward IS/OOS Arena (`QUBO`, optional `QUBO-L1`, `Shrunk Markowitz`,
    `Risk Parity`, `HRP`, `1/N`, `SPY`).
    Supports Raw A_t vs. A_t + T_t + R_t ablation via `enable_timing_overlay` / `enable_risk_overlay`.
    Applies the mandatory honest `PROMOTE / KILL` rule against BOTH `1/N` AND `SPY` on OOS after costs.
    """
    cfg = risk_cfg or load_risk_config()
    rf_annual = float(cfg.get("execution", {}).get("rf_annual", 0.038))
    clean_p = prices_df.sort_index().ffill().dropna(how="any")
    strat_list = ARENA_STRATEGIES_WITH_L1 if include_qubo_l1 else ARENA_STRATEGIES

    if spy_series is not None and not spy_series.empty:
        spy_aligned = spy_series.reindex(clean_p.index).ffill().bfill()
    elif "SPY" in clean_p.columns:
        spy_aligned = clean_p["SPY"]
    else:
        spy_aligned = clean_p.mean(axis=1)

    runs: dict[str, dict[str, Any]] = {}
    for sk, _ in strat_list:
        runs[sk] = run_single_strategy_pipeline(
            clean_p,
            strategy_key=sk,
            spy_series=spy_aligned,
            vix_series=vix_series,
            risk_cfg=cfg,
            initial_cash=initial_cash,
            enable_timing_overlay=enable_timing_overlay,
            enable_risk_overlay=enable_risk_overlay,
            qubo_backend=qubo_backend,
            qubo_turnover_gamma=qubo_turnover_gamma,
        )

    test_dates = runs["equal_weight"]["equity"].index
    split_ts = pd.Timestamp(oos_split_date)
    is_mask = test_dates < split_ts
    oos_mask = test_dates >= split_ts

    # Fallback 65% / 35% split if dataset dates do not straddle oos_split_date
    if int(np.sum(is_mask)) < 60 or int(np.sum(oos_mask)) < 60:
        sp = int(len(test_dates) * 0.65)
        split_ts = test_dates[sp]
        is_mask = test_dates < split_ts
        oos_mask = test_dates >= split_ts

    bench_eq_full = runs["spy_benchmark"]["equity"]
    bench_rets_full = bench_eq_full.pct_change().fillna(0.0)

    metrics_map: dict[str, dict[str, dict[str, Any]]] = {}
    for sk, _ in strat_list:
        r = runs[sk]
        eq = r["equity"]
        turn = r["turnover"]
        cost = r["costs"]

        eq_is = eq.loc[is_mask]
        eq_oos = eq.loc[oos_mask]
        # Re-base OOS equity to initial_cash for clear OOS standalone comparison
        eq_oos_rebased = (eq_oos / max(float(eq_oos.iloc[0]), 1e-6)) * float(initial_cash)

        metrics_map[sk] = {
            "FULL": _compute_perf_metrics(eq, bench_rets_full, turn, cost, rf_annual=rf_annual),
            "IS": _compute_perf_metrics(eq_is, bench_rets_full, turn, cost, rf_annual=rf_annual),
            "OOS": _compute_perf_metrics(eq_oos_rebased, bench_rets_full, turn, cost, rf_annual=rf_annual),
        }

    # Strict PROMOTE / KILL Mirror against BOTH 1/N AND SPY on OOS after costs
    ew_oos = metrics_map["equal_weight"]["OOS"]
    spy_oos = metrics_map["spy_benchmark"]["OOS"]
    sharpe_hurdle = max(ew_oos["sharpe"], spy_oos["sharpe"])
    cagr_hurdle = max(ew_oos["cagr_pct"], spy_oos["cagr_pct"])

    summary_rows: list[dict[str, Any]] = []
    verdicts: dict[str, dict[str, Any]] = {}
    for sk, display_name in strat_list:
        m_is = metrics_map[sk]["IS"]
        m_oos = metrics_map[sk]["OOS"]
        m_full = metrics_map[sk]["FULL"]

        if sk in ("equal_weight", "spy_benchmark"):
            verdict = "BENCHMARK"
            reason = "Reference Benchmark Mirror"
        else:
            beats_sharpe = m_oos["sharpe"] > sharpe_hurdle
            beats_cagr = m_oos["cagr_pct"] > cagr_hurdle
            if beats_sharpe and beats_cagr:
                verdict = "PROMOTE"
                reason = f"Beats both 1/N & SPY OOS (Sharpe {m_oos['sharpe']:.2f} > {sharpe_hurdle:.2f}, CAGR {m_oos['cagr_pct']:+.1f}% > {cagr_hurdle:+.1f}%)"
            else:
                verdict = "KILL"
                fails = []
                if not beats_sharpe:
                    fails.append(f"OOS Sharpe {m_oos['sharpe']:.2f} <= hurdle {sharpe_hurdle:.2f}")
                if not beats_cagr:
                    fails.append(f"OOS CAGR {m_oos['cagr_pct']:+.1f}% <= hurdle {cagr_hurdle:+.1f}%")
                reason = "; ".join(fails)

        verdicts[sk] = {"verdict": verdict, "reason": reason, "backend": runs[sk]["backend_used"]}

        summary_rows.append({
            "Strategy": display_name,
            "Key": sk,
            "Verdict": verdict,
            "IS CAGR (%)": m_is["cagr_pct"],
            "IS Sharpe": m_is["sharpe"],
            "IS MaxDD (%)": m_is["max_dd_pct"],
            "OOS CAGR (%)": m_oos["cagr_pct"],
            "OOS Sharpe": m_oos["sharpe"],
            "OOS Calmar": m_oos["calmar"],
            "OOS MaxDD (%)": m_oos["max_dd_pct"],
            "OOS Turnover (%/yr)": m_oos["annual_turnover_pct"],
            "OOS Cost Drag (%)": m_oos["total_cost_drag_pct"],
            "OOS Beta": m_oos["beta"],
            "OOS Alpha (%/yr)": m_oos["alpha_annual_pct"],
            "OOS Net Equity ($)": m_oos["final_equity"],
            "Full Net Equity ($)": m_full["final_equity"],
            "Verdict Reason": reason,
        })

    summary_df = pd.DataFrame(summary_rows)
    equity_curves_full = pd.DataFrame({sk: runs[sk]["equity"] for sk, _ in strat_list})
    equity_curves_oos = pd.DataFrame({
        sk: (runs[sk]["equity"].loc[oos_mask] / max(float(runs[sk]["equity"].loc[oos_mask].iloc[0]), 1e-6)) * float(initial_cash)
        for sk, _ in strat_list
    })

    latest_macro = compute_macro_regime_snapshot(spy_aligned, vix_series, risk_cfg=cfg)
    return {
        "universe_name": universe_name,
        "symbols": list(clean_p.columns),
        "has_survivorship_bias": bool(has_survivorship_bias),
        "is_period": f"{test_dates[is_mask][0].date()} ~ {test_dates[is_mask][-1].date()}",
        "oos_period": f"{test_dates[oos_mask][0].date()} ~ {test_dates[oos_mask][-1].date()}",
        "overlay_mode": "A_t + T_t + R_t" if (enable_timing_overlay and enable_risk_overlay) else "Raw A_t (No Overlay)",
        "summary_df": summary_df,
        "metrics_map": metrics_map,
        "verdicts": verdicts,
        "equity_curves_full": equity_curves_full,
        "equity_curves_oos": equity_curves_oos,
        "runs": runs,
        "latest_macro": latest_macro,
        "qubo_backend": runs["qubo"]["backend_used"],
        "risk_cfg": cfg,
    }


def run_ablation_comparison(
    prices_df: pd.DataFrame,
    spy_series: pd.Series | None = None,
    vix_series: pd.Series | None = None,
    universe_name: str = "Cross-Asset ETF Pool (Survivor-Bias-Free)",
    has_survivorship_bias: bool = False,
    oos_split_date: str = "2023-01-01",
    risk_cfg: dict[str, Any] | None = None,
    qubo_backend: str = "auto",
) -> dict[str, Any]:
    """
    Phase 3 Task 3A Ablation Engine:
    Directly compares `Raw A_t` (enable_timing_overlay=False, enable_risk_overlay=False)
    versus `A_t + Dual-Speed R_t` (enable_timing_overlay=True, enable_risk_overlay=True)
    across all 7 strategies including `QUBO` vs. `QUBO-L1`.
    """
    raw_arena = run_walk_forward_arena(
        prices_df=prices_df,
        spy_series=spy_series,
        vix_series=vix_series,
        universe_name=universe_name,
        has_survivorship_bias=has_survivorship_bias,
        oos_split_date=oos_split_date,
        risk_cfg=risk_cfg,
        qubo_backend=qubo_backend,
        include_qubo_l1=True,
        enable_timing_overlay=False,
        enable_risk_overlay=False,
    )
    risk_arena = run_walk_forward_arena(
        prices_df=prices_df,
        spy_series=spy_series,
        vix_series=vix_series,
        universe_name=universe_name,
        has_survivorship_bias=has_survivorship_bias,
        oos_split_date=oos_split_date,
        risk_cfg=risk_cfg,
        qubo_backend=qubo_backend,
        include_qubo_l1=True,
        enable_timing_overlay=True,
        enable_risk_overlay=True,
    )

    ablation_rows: list[dict[str, Any]] = []
    for sk, display_name in ARENA_STRATEGIES_WITH_L1:
        m_raw = raw_arena["metrics_map"][sk]["OOS"]
        m_rsk = risk_arena["metrics_map"][sk]["OOS"]
        ablation_rows.append({
            "Strategy": display_name,
            "Key": sk,
            "Raw A_t OOS CAGR (%)": m_raw["cagr_pct"],
            "Raw A_t OOS Sharpe": m_raw["sharpe"],
            "Raw A_t OOS MaxDD (%)": m_raw["max_dd_pct"],
            "Raw A_t OOS Calmar": m_raw["calmar"],
            "Raw A_t Turnover (%/yr)": m_raw["annual_turnover_pct"],
            "Raw Verdict": raw_arena["verdicts"][sk]["verdict"],
            "A_t+R_t OOS CAGR (%)": m_rsk["cagr_pct"],
            "A_t+R_t OOS Sharpe": m_rsk["sharpe"],
            "A_t+R_t OOS MaxDD (%)": m_rsk["max_dd_pct"],
            "A_t+R_t OOS Calmar": m_rsk["calmar"],
            "A_t+R_t Turnover (%/yr)": m_rsk["annual_turnover_pct"],
            "A_t+R_t Verdict": risk_arena["verdicts"][sk]["verdict"],
            "Delta MaxDD (%)": round(m_rsk["max_dd_pct"] - m_raw["max_dd_pct"], 2),
            "Delta Sharpe": round(m_rsk["sharpe"] - m_raw["sharpe"], 3),
        })

    return {
        "universe_name": universe_name,
        "has_survivorship_bias": has_survivorship_bias,
        "is_period": risk_arena["is_period"],
        "oos_period": risk_arena["oos_period"],
        "raw_arena": raw_arena,
        "risk_arena": risk_arena,
        "ablation_df": pd.DataFrame(ablation_rows),
    }
