"""
quant_lab/research_lab/sandbox_runner.py — Phase 3 Master Zero-Look-Ahead & Falsification Harness
=================================================================================================
Coordinates all Phase 3 experiments in a strictly Point-in-Time, after-cost, honest `PROMOTE / KILL`
sandbox across:
- Task 3A: QUBO vs. QUBO-L1 turnover penalty + Raw A_t vs. A_t + R_t ablation
- Task 3B: 22-feature Pine-compatible library + Alpha-GPT 3-Gate IS -> OOS blind mining
- Task 3C: Head-to-head falsification of V1 (CBOE proxy), Q2 (QHO), Q3 (DTQW), Q4 (QPL vs ATR/BB),
           and strictly causal Chanlun right-side filter
- Mandatory 3-cutoff random future perturbation zero-look-ahead audit (`max_diff == 0.0`) on EVERY module.
"""

from __future__ import annotations

import datetime
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant_lab.data_provider import PublicYFinanceProvider
from quant_lab.macro_regime import load_risk_config
from quant_lab.pipeline import (
    ETF_CROSS_ASSET_UNIVERSE,
    US_SELECTED_STOCK_UNIVERSE,
    _compute_perf_metrics,
    run_ablation_comparison,
    run_single_strategy_pipeline,
    run_zero_lookahead_perturbation_check,
)
from quant_lab.research_lab.alpha_gpt_miner import (
    AlphaNode,
    compute_rank_ic_stats,
    evaluate_alpha_tree,
    run_alpha_gpt_three_gate_mining,
)
from quant_lab.research_lab.chanlun import compute_causal_chanlun_signals
from quant_lab.research_lab.feature_library import build_feature_panel
from quant_lab.research_lab.quantum_models import (
    compute_qpl_vs_traditional_signals,
    compute_rolling_dtqw_decoherence,
    compute_rolling_qho_series,
)
from quant_lab.research_lab.vol_surface import compute_cboe_proxy_signals

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
PHASE3_CACHE_JSON = CACHE_DIR / "phase3_falsification_results.json"


def _series_max_abs_diff(a: pd.Series | pd.DataFrame, b: pd.Series | pd.DataFrame) -> float:
    va = np.asarray(a.values, dtype=float)
    vb = np.asarray(b.values, dtype=float)
    both_nan = np.isnan(va) & np.isnan(vb)
    mismatch_nan = np.isnan(va) ^ np.isnan(vb)
    if np.any(mismatch_nan):
        return float("inf")
    valid = ~both_nan
    if not np.any(valid):
        return 0.0
    return float(np.max(np.abs(va[valid] - vb[valid])))


def run_phase3_zero_lookahead_audit(
    ohlcv_map: dict[str, pd.DataFrame],
    cboe_map: dict[str, pd.Series],
    seed: int = 2026,
) -> dict[str, Any]:
    """
    Mandatory 3-cutoff random future perturbation zero-look-ahead self-check across ALL 7 Phase 3
    research modules: V1 CBOE Proxy, Q2 QHO, Q3 DTQW, Q4 QPL, Causal Chanlun, Alpha-GPT Tree, QUBO-L1.
    Every cutoff must yield `max_diff == 0.0` strictly on all timestamps `<= cutoff`.
    """
    symbols = list(ohlcv_map.keys())
    rep_sym = "SPY" if "SPY" in ohlcv_map else symbols[0]
    rep_df = ohlcv_map[rep_sym].sort_index().copy()
    n_rep = len(rep_df)
    if n_rep < 350:
        raise ValueError(f"Need >= 350 rows for 3-cutoff Phase 3 zero-look-ahead audit, got {n_rep}.")

    cut_indices = [int(n_rep * 0.45), int(n_rep * 0.65), int(n_rep * 0.82)]
    rng = np.random.default_rng(seed)

    # Align CBOE series to rep_df.index
    idx = rep_df.index
    vix_s = cboe_map.get("^VIX", pd.Series(20.0, index=idx)).reindex(idx).ffill().bfill()
    vix3m_s = cboe_map.get("^VIX3M", vix_s * 1.06).reindex(idx).ffill().bfill()
    skew_s = cboe_map.get("^SKEW", pd.Series(130.0, index=idx)).reindex(idx).ffill().bfill()
    vvix_s = cboe_map.get("^VVIX", pd.Series(95.0, index=idx)).reindex(idx).ffill().bfill()

    # Pre-compute baselines once
    base_v1 = compute_cboe_proxy_signals(vix_s, vix3m_s, skew_s, vvix_s)
    base_q2 = compute_rolling_qho_series(rep_df["Close"], window=126, step=5)
    base_q3 = compute_rolling_dtqw_decoherence(rep_df["Close"], window=126)
    base_q4 = compute_qpl_vs_traditional_signals(rep_df, window=252)
    base_cl = compute_causal_chanlun_signals(rep_df)

    sub_syms = symbols[: min(5, len(symbols))]
    sub_map = {s: ohlcv_map[s].reindex(idx).ffill().bfill() for s in sub_syms}
    base_panel, base_close = build_feature_panel(sub_map)
    test_tree = AlphaNode(
        "sub",
        children=(
            AlphaNode("cs_rank", children=(AlphaNode("feature", "sharpe_63"),)),
            AlphaNode("cs_rank", children=(AlphaNode("feature", "atr_norm_14"),)),
        ),
    )
    base_agpt = evaluate_alpha_tree(test_tree, base_panel)

    # Also run QUBO-L1 pipeline 3-cutoff check via Phase 1 harness
    qubo_l1_zla = run_zero_lookahead_perturbation_check(
        base_close,
        spy_series=rep_df["Close"],
        vix_series=vix_s,
        strategies=["qubo_l1"],
        seed=seed,
    )

    module_max_diffs: dict[str, float] = {
        "V1_CBOE_Proxy": 0.0,
        "Q2_QHO": 0.0,
        "Q3_DTQW": 0.0,
        "Q4_QPL": 0.0,
        "Chanlun_RightSide": 0.0,
        "AlphaGPT_FeatureTree": 0.0,
        "QUBO_L1_Pipeline": max(qubo_l1_zla["global_max_weight_diff"], qubo_l1_zla["global_max_equity_diff"]),
    }

    cutoff_dates: list[str] = []
    for c_idx in cut_indices:
        cutoff_dates.append(str(idx[c_idx].date()))
        n_fut = n_rep - (c_idx + 1)

        # Perturb CBOE series strictly AFTER c_idx
        p_vix = vix_s.copy()
        p_vix3m = vix3m_s.copy()
        p_skew = skew_s.copy()
        p_vvix = vvix_s.copy()
        p_vix.iloc[c_idx + 1 :] = np.clip(p_vix.iloc[c_idx + 1 :].values * np.exp(rng.normal(0.0, 0.35, n_fut)), 8.0, 95.0)
        p_vix3m.iloc[c_idx + 1 :] = np.clip(p_vix3m.iloc[c_idx + 1 :].values * np.exp(rng.normal(0.0, 0.35, n_fut)), 8.0, 95.0)
        p_skew.iloc[c_idx + 1 :] = np.clip(p_skew.iloc[c_idx + 1 :].values * np.exp(rng.normal(0.0, 0.20, n_fut)), 100.0, 180.0)
        p_vvix.iloc[c_idx + 1 :] = np.clip(p_vvix.iloc[c_idx + 1 :].values * np.exp(rng.normal(0.0, 0.30, n_fut)), 60.0, 180.0)

        pert_v1 = compute_cboe_proxy_signals(p_vix, p_vix3m, p_skew, p_vvix)
        module_max_diffs["V1_CBOE_Proxy"] = max(
            module_max_diffs["V1_CBOE_Proxy"],
            _series_max_abs_diff(base_v1.iloc[: c_idx + 1], pert_v1.iloc[: c_idx + 1]),
        )

        # Perturb single-asset OHLCV strictly AFTER c_idx (cast numeric cols to float for Pandas 3.0 safety)
        p_rep = rep_df.astype(float).copy()
        shock_1d = np.exp(rng.normal(0.0, 0.30, n_fut))
        for col in ("Open", "High", "Low", "Close"):
            if col in p_rep.columns:
                p_rep.iloc[c_idx + 1 :, p_rep.columns.get_loc(col)] = p_rep[col].iloc[c_idx + 1 :].values * shock_1d
        if "Volume" in p_rep.columns:
            p_rep.iloc[c_idx + 1 :, p_rep.columns.get_loc("Volume")] = p_rep["Volume"].iloc[c_idx + 1 :].values * np.exp(rng.normal(0.0, 0.40, n_fut))

        pert_q2 = compute_rolling_qho_series(p_rep["Close"], window=126, step=5)
        pert_q3 = compute_rolling_dtqw_decoherence(p_rep["Close"], window=126)
        pert_q4 = compute_qpl_vs_traditional_signals(p_rep, window=252)
        pert_cl = compute_causal_chanlun_signals(p_rep)

        module_max_diffs["Q2_QHO"] = max(module_max_diffs["Q2_QHO"], _series_max_abs_diff(base_q2.iloc[: c_idx + 1], pert_q2.iloc[: c_idx + 1]))
        module_max_diffs["Q3_DTQW"] = max(module_max_diffs["Q3_DTQW"], _series_max_abs_diff(base_q3.iloc[: c_idx + 1], pert_q3.iloc[: c_idx + 1]))
        module_max_diffs["Q4_QPL"] = max(module_max_diffs["Q4_QPL"], _series_max_abs_diff(base_q4.iloc[: c_idx + 1], pert_q4.iloc[: c_idx + 1]))
        module_max_diffs["Chanlun_RightSide"] = max(module_max_diffs["Chanlun_RightSide"], _series_max_abs_diff(base_cl.iloc[: c_idx + 1], pert_cl.iloc[: c_idx + 1]))

        # Perturb multi-asset panel strictly AFTER c_idx for Alpha-GPT
        pert_sub_map: dict[str, pd.DataFrame] = {}
        for s in sub_syms:
            sdf = sub_map[s].astype(float).copy()
            sh = np.exp(rng.normal(0.0, 0.30, n_fut))
            for col in ("Open", "High", "Low", "Close"):
                if col in sdf.columns:
                    sdf.iloc[c_idx + 1 :, sdf.columns.get_loc(col)] = sdf[col].iloc[c_idx + 1 :].values * sh
            pert_sub_map[s] = sdf
        pert_panel, _ = build_feature_panel(pert_sub_map)
        pert_agpt = evaluate_alpha_tree(test_tree, pert_panel)
        module_max_diffs["AlphaGPT_FeatureTree"] = max(
            module_max_diffs["AlphaGPT_FeatureTree"],
            _series_max_abs_diff(base_agpt.iloc[: c_idx + 1], pert_agpt.iloc[: c_idx + 1]),
        )

    rows = [
        {
            "Module": mod,
            "Cutoffs": ", ".join(cutoff_dates),
            "Max_Pre_Cutoff_Diff": float(diff),
            "Passed": bool(diff == 0.0),
        }
        for mod, diff in module_max_diffs.items()
    ]
    all_passed = all(r["Passed"] for r in rows)
    return {
        "passed": all_passed,
        "cutoff_dates": cutoff_dates,
        "module_max_diffs": module_max_diffs,
        "audit_rows": rows,
        "qubo_l1_cutoffs": qubo_l1_zla["cutoffs"],
    }


def _split_is_oos_metrics(
    run_dict: dict[str, Any],
    bench_rets: pd.Series,
    oos_split_date: str = "2023-01-01",
    rf_annual: float = 0.038,
) -> dict[str, dict[str, Any]]:
    eq = run_dict["equity"]
    turn = run_dict["turnover"]
    cost = run_dict["costs"]
    split_ts = pd.Timestamp(oos_split_date)
    is_mask = eq.index < split_ts
    oos_mask = eq.index >= split_ts
    eq_is = eq.loc[is_mask]
    eq_oos = (eq.loc[oos_mask] / max(float(eq.loc[oos_mask].iloc[0]), 1e-6)) * 100000.0
    return {
        "IS": _compute_perf_metrics(eq_is, bench_rets, turn, cost, rf_annual=rf_annual),
        "OOS": _compute_perf_metrics(eq_oos, bench_rets, turn, cost, rf_annual=rf_annual),
        "FULL": _compute_perf_metrics(eq, bench_rets, turn, cost, rf_annual=rf_annual),
    }


def _load_cached_ohlcv_universe(symbols: list[str], start: str = "2018-01-01", end: str = "2026-12-16") -> dict[str, pd.DataFrame]:
    prov = PublicYFinanceProvider()
    out: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        df = prov.get_history(sym, start=start, end=end)
        if not df.empty and "Close" in df.columns:
            out[sym] = df
    return out


def run_full_phase3_falsification_suite(
    start_date: str = "2018-01-01",
    end_date: str = "2026-12-16",
    oos_split_date: str = "2023-01-01",
    save_json: bool = True,
) -> dict[str, Any]:
    """
    Execute the complete real-market Phase 3 verification & falsification suite:
    - Task 3A: QUBO vs. QUBO-L1 + Raw A_t vs. A_t + R_t Ablation on ETF & US Stock pools
    - Task 3B: Pine-compatible 22-feature pool + Alpha-GPT 3-Gate mining on ETF & US Stock pools
    - Task 3C: Independent sandbox falsification of V1 (CBOE Proxy), Q2 (QHO), Q3 (DTQW),
               Q4 (QPL vs ATR/BB), and Causal Chanlun Filter
    - Full 7-module 3-cutoff zero-look-ahead audit (`max_diff == 0.0`).
    """
    cfg = load_risk_config()
    rf_annual = float(cfg.get("execution", {}).get("rf_annual", 0.038))

    etf_ohlcv = _load_cached_ohlcv_universe(ETF_CROSS_ASSET_UNIVERSE, start=start_date, end=end_date)
    stk_ohlcv = _load_cached_ohlcv_universe(US_SELECTED_STOCK_UNIVERSE, start=start_date, end=end_date)
    cboe_raw = _load_cached_ohlcv_universe(["^VIX", "^VIX3M", "^SKEW", "^VVIX"], start=start_date, end=end_date)
    cboe_close = {k: v["Close"] for k, v in cboe_raw.items() if not v.empty}

    etf_panel, etf_close = build_feature_panel(etf_ohlcv)
    stk_panel, stk_close = build_feature_panel(stk_ohlcv)

    spy_s = etf_close["SPY"]
    vix_s = cboe_close.get("^VIX")

    # ------------------------------------------------------------------
    # 0. Mandatory 3-Cutoff Zero-Look-Ahead Audit across all 7 modules
    # ------------------------------------------------------------------
    zla_audit = run_phase3_zero_lookahead_audit(etf_ohlcv, cboe_close, seed=2026)

    # ------------------------------------------------------------------
    # 1. Task 3A: QUBO-L1 & Raw A_t vs A_t+R_t Ablation (Both Universes)
    # ------------------------------------------------------------------
    etf_ablation = run_ablation_comparison(
        etf_close, spy_series=spy_s, vix_series=vix_s,
        universe_name="Cross-Asset ETF Pool (Survivor-Bias-Free)",
        has_survivorship_bias=False, oos_split_date=oos_split_date, risk_cfg=cfg,
    )
    stk_ablation = run_ablation_comparison(
        stk_close, spy_series=spy_s, vix_series=vix_s,
        universe_name="US Selected Blue-Chip Stock Pool (Survivorship Bias Disclosed)",
        has_survivorship_bias=True, oos_split_date=oos_split_date, risk_cfg=cfg,
    )

    # ------------------------------------------------------------------
    # 2. Task 3B: Alpha-GPT Three-Gate Cross-Sectional Mining
    # ------------------------------------------------------------------
    agpt_etf = run_alpha_gpt_three_gate_mining(etf_panel, etf_close, oos_split_date=oos_split_date)
    agpt_stk = run_alpha_gpt_three_gate_mining(stk_panel, stk_close, oos_split_date=oos_split_date)

    # ------------------------------------------------------------------
    # 3. Task 3C: Sandbox Falsification of V1, Q2, Q3, Q4, and Chanlun
    # ------------------------------------------------------------------
    spy_bench_rets = etf_ablation["risk_arena"]["runs"]["spy_benchmark"]["equity"].pct_change().fillna(0.0)
    base_hrp_risk = etf_ablation["risk_arena"]["metrics_map"]["hrp"]
    base_hrp_raw = etf_ablation["raw_arena"]["metrics_map"]["hrp"]

    # 3C-1: Module V1 (CBOE Proxy Track -> R_t on ETF Pool)
    v1_df = compute_cboe_proxy_signals(
        cboe_close["^VIX"],
        cboe_close.get("^VIX3M"),
        cboe_close.get("^SKEW"),
        cboe_close.get("^VVIX"),
    ).reindex(etf_close.index).ffill()

    def _v1_cap(dt, _p, _spy, _vix):
        return float(v1_df.loc[dt, "v1_exposure_cap"]) if dt in v1_df.index else 1.0

    v1_run = run_single_strategy_pipeline(
        etf_close, "hrp", spy_series=spy_s, vix_series=vix_s, risk_cfg=cfg,
        enable_timing_overlay=True, enable_risk_overlay=True, custom_risk_cap_fn=_v1_cap,
    )
    v1_m = _split_is_oos_metrics(v1_run, spy_bench_rets, oos_split_date=oos_split_date, rf_annual=rf_annual)
    v1_d_sharpe = round(v1_m["OOS"]["sharpe"] - base_hrp_risk["OOS"]["sharpe"], 3)
    v1_d_mdd = round(v1_m["OOS"]["max_dd_pct"] - base_hrp_risk["OOS"]["max_dd_pct"], 2)
    v1_d_calmar = round(v1_m["OOS"]["calmar"] - base_hrp_risk["OOS"]["calmar"], 3)
    v1_promote = (v1_d_sharpe > 0.02 and v1_d_mdd <= 0.0) or (v1_d_calmar > 0.05 and v1_d_sharpe >= 0.0)
    v1_verdict = "PROMOTE" if v1_promote else "KILL"

    # 3C-2: Module Q2 (QHO Fat-Tail Excitation -> R_t on ETF Pool + V1 Complementarity)
    q2_df = compute_rolling_qho_series(spy_s, window=126, step=5).reindex(etf_close.index).ffill()
    corr_q2_skew = float(q2_df["qho_excited_ratio"].corr(v1_df["skew"], method="spearman"))
    corr_q2_vvix = float(q2_df["qho_excited_ratio"].corr(v1_df["vvix"], method="spearman"))

    def _q2_cap(dt, _p, _spy, _vix):
        return float(q2_df.loc[dt, "q2_exposure_cap"]) if dt in q2_df.index else 1.0

    q2_run = run_single_strategy_pipeline(
        etf_close, "hrp", spy_series=spy_s, vix_series=vix_s, risk_cfg=cfg,
        enable_timing_overlay=True, enable_risk_overlay=True, custom_risk_cap_fn=_q2_cap,
    )
    q2_m = _split_is_oos_metrics(q2_run, spy_bench_rets, oos_split_date=oos_split_date, rf_annual=rf_annual)
    q2_d_sharpe = round(q2_m["OOS"]["sharpe"] - base_hrp_risk["OOS"]["sharpe"], 3)
    q2_d_mdd = round(q2_m["OOS"]["max_dd_pct"] - base_hrp_risk["OOS"]["max_dd_pct"], 2)
    q2_d_calmar = round(q2_m["OOS"]["calmar"] - base_hrp_risk["OOS"]["calmar"], 3)
    q2_verdict = "PROMOTE" if ((q2_d_sharpe > 0.02 and q2_d_mdd <= 0.0) or (q2_d_calmar > 0.05 and q2_d_sharpe >= 0.0)) else "KILL"

    # 3C-3: Module Q3 (DTQW Decoherence -> T_t / R_t on ETF Pool)
    q3_df = compute_rolling_dtqw_decoherence(spy_s, window=126).reindex(etf_close.index).ffill()

    def _q3_cap(dt, _p, _spy, _vix):
        return float(q3_df.loc[dt, "q3_regime_mult"]) if dt in q3_df.index else 1.0

    q3_run = run_single_strategy_pipeline(
        etf_close, "hrp", spy_series=spy_s, vix_series=vix_s, risk_cfg=cfg,
        enable_timing_overlay=True, enable_risk_overlay=True, custom_risk_cap_fn=_q3_cap,
    )
    q3_m = _split_is_oos_metrics(q3_run, spy_bench_rets, oos_split_date=oos_split_date, rf_annual=rf_annual)
    q3_d_sharpe = round(q3_m["OOS"]["sharpe"] - base_hrp_risk["OOS"]["sharpe"], 3)
    q3_d_mdd = round(q3_m["OOS"]["max_dd_pct"] - base_hrp_risk["OOS"]["max_dd_pct"], 2)
    q3_d_calmar = round(q3_m["OOS"]["calmar"] - base_hrp_risk["OOS"]["calmar"], 3)
    q3_verdict = "PROMOTE" if ((q3_d_sharpe > 0.02 and q3_d_mdd <= 0.0) or (q3_d_calmar > 0.05 and q3_d_sharpe >= 0.0)) else "KILL"

    # 3C-4: Module Q4 (QPL / SEQF vs. ATR Channel vs. Bollinger Bands on BOTH Pools)
    def _eval_q4_head_to_head(ohlcv_dict: dict[str, pd.DataFrame], close_df: pd.DataFrame) -> dict[str, Any]:
        qpl_cols, atr_cols, bb_cols = {}, {}, {}
        for sym, sdf in ohlcv_dict.items():
            qdf = compute_qpl_vs_traditional_signals(sdf, window=252).reindex(close_df.index)
            qpl_cols[sym] = qdf["qpl_score"]
            atr_cols[sym] = qdf["atr_channel_score"]
            bb_cols[sym] = qdf["bb_z_score"]
        qpl_p = pd.DataFrame(qpl_cols, index=close_df.index)
        atr_p = pd.DataFrame(atr_cols, index=close_df.index)
        bb_p = pd.DataFrame(bb_cols, index=close_df.index)
        split_ts = pd.Timestamp(oos_split_date)
        is_m, oos_m = close_df.index < split_ts, close_df.index >= split_ts
        out_m = {}
        for nm, sig_df in [("Q4_QPL", qpl_p), ("ATR_Channel", atr_p), ("Bollinger_Bands", bb_p)]:
            out_m[nm] = {
                "IS": compute_rank_ic_stats(sig_df.loc[is_m], close_df.loc[is_m], horizon_days=21),
                "OOS": compute_rank_ic_stats(sig_df.loc[oos_m], close_df.loc[oos_m], horizon_days=21),
            }
        q_ic = out_m["Q4_QPL"]["OOS"]["mean_ic"]
        q_ir = out_m["Q4_QPL"]["OOS"]["icir"]
        best_trad_ic = max(out_m["ATR_Channel"]["OOS"]["mean_ic"], out_m["Bollinger_Bands"]["OOS"]["mean_ic"])
        best_trad_ir = max(out_m["ATR_Channel"]["OOS"]["icir"], out_m["Bollinger_Bands"]["OOS"]["icir"])
        out_m["verdict"] = "PROMOTE" if (q_ic > best_trad_ic + 0.01 and q_ir > best_trad_ir + 0.05 and q_ic > 0.02) else "KILL"
        return out_m

    q4_etf = _eval_q4_head_to_head(etf_ohlcv, etf_close)
    q4_stk = _eval_q4_head_to_head(stk_ohlcv, stk_close)

    # 3C-5: Strictly Causal Chanlun Right-Side Timing Filter (-> T_t on BOTH Pools)
    def _eval_chanlun_overlay(
        ohlcv_dict: dict[str, pd.DataFrame],
        close_df: pd.DataFrame,
        base_raw_metrics: dict[str, Any],
        bench_r: pd.Series,
    ) -> dict[str, Any]:
        cl_mult_map = {}
        for sym in close_df.columns:
            cdf = compute_causal_chanlun_signals(ohlcv_dict[sym]).reindex(close_df.index).ffill()
            cl_mult_map[sym] = cdf["chanlun_timing_mult"].fillna(1.0)
        cl_df = pd.DataFrame(cl_mult_map, index=close_df.index)

        def _cl_timing(w_in: np.ndarray, prices_le_t: pd.DataFrame, dt: pd.Timestamp) -> np.ndarray:
            if dt not in cl_df.index:
                return w_in
            mults = cl_df.loc[dt, list(prices_le_t.columns)].values.astype(float)
            w_adj = np.asarray(w_in, dtype=float) * mults
            s = float(np.sum(w_adj))
            if s > 1.0:
                w_adj = w_adj / s
            return w_adj

        cl_run = run_single_strategy_pipeline(
            close_df, "hrp", spy_series=spy_s, vix_series=vix_s, risk_cfg=cfg,
            enable_timing_overlay=False, enable_risk_overlay=False, custom_timing_fn=_cl_timing,
        )
        m = _split_is_oos_metrics(cl_run, bench_r, oos_split_date=oos_split_date, rf_annual=rf_annual)
        d_sh = round(m["OOS"]["sharpe"] - base_raw_metrics["OOS"]["sharpe"], 3)
        d_mdd = round(m["OOS"]["max_dd_pct"] - base_raw_metrics["OOS"]["max_dd_pct"], 2)
        d_cagr = round(m["OOS"]["cagr_pct"] - base_raw_metrics["OOS"]["cagr_pct"], 2)
        verdict = "PROMOTE" if (d_sh > 0.03 and d_cagr > 0.0) else "KILL"
        return {
            "metrics": m,
            "baseline_raw_hrp": base_raw_metrics,
            "delta_oos_sharpe": d_sh,
            "delta_oos_cagr_pct": d_cagr,
            "delta_oos_maxdd_pct": d_mdd,
            "verdict": verdict,
        }

    stk_bench_rets = stk_ablation["risk_arena"]["runs"]["spy_benchmark"]["equity"].pct_change().fillna(0.0)
    cl_etf = _eval_chanlun_overlay(etf_ohlcv, etf_close, base_hrp_raw, spy_bench_rets)
    cl_stk = _eval_chanlun_overlay(stk_ohlcv, stk_close, stk_ablation["raw_arena"]["metrics_map"]["hrp"], stk_bench_rets)

    # ------------------------------------------------------------------
    # Master Falsification Verdict Scorecard
    # ------------------------------------------------------------------
    q_etf_orig = etf_ablation["risk_arena"]["metrics_map"]["qubo"]["OOS"]
    q_etf_l1 = etf_ablation["risk_arena"]["metrics_map"]["qubo_l1"]["OOS"]
    q_stk_orig = stk_ablation["risk_arena"]["metrics_map"]["qubo"]["OOS"]
    q_stk_l1 = stk_ablation["risk_arena"]["metrics_map"]["qubo_l1"]["OOS"]

    master_verdicts = [
        {
            "Module": "QUBO-L1 Turnover Penalty (ETF)",
            "Layer": "A_t",
            "OOS_Metric": f"CAGR {q_etf_l1['cagr_pct']:+.2f}%, Sharpe {q_etf_l1['sharpe']:.3f}, Turn {q_etf_l1['annual_turnover_pct']:.0f}%",
            "Baseline_OOS": f"QUBO: CAGR {q_etf_orig['cagr_pct']:+.2f}%, Sharpe {q_etf_orig['sharpe']:.3f}, Turn {q_etf_orig['annual_turnover_pct']:.0f}% | 1/N Sharpe {etf_ablation['risk_arena']['metrics_map']['equal_weight']['OOS']['sharpe']:.3f}",
            "Zero_Lookahead": "0.0 (PASS)" if zla_audit["module_max_diffs"]["QUBO_L1_Pipeline"] == 0.0 else "FAIL",
            "Verdict": etf_ablation["risk_arena"]["verdicts"]["qubo_l1"]["verdict"],
            "Rationale": f"Turnover {q_etf_orig['annual_turnover_pct']:.0f}%->{q_etf_l1['annual_turnover_pct']:.0f}%, Cost {q_etf_orig['total_cost_drag_pct']:.2f}%->{q_etf_l1['total_cost_drag_pct']:.2f}%; {etf_ablation['risk_arena']['verdicts']['qubo_l1']['reason']}",
        },
        {
            "Module": "QUBO-L1 Turnover Penalty (Stocks*)",
            "Layer": "A_t",
            "OOS_Metric": f"CAGR {q_stk_l1['cagr_pct']:+.2f}%, Sharpe {q_stk_l1['sharpe']:.3f}, Turn {q_stk_l1['annual_turnover_pct']:.0f}%",
            "Baseline_OOS": f"QUBO: CAGR {q_stk_orig['cagr_pct']:+.2f}%, Sharpe {q_stk_orig['sharpe']:.3f}, Turn {q_stk_orig['annual_turnover_pct']:.0f}%",
            "Zero_Lookahead": "0.0 (PASS)" if zla_audit["module_max_diffs"]["QUBO_L1_Pipeline"] == 0.0 else "FAIL",
            "Verdict": stk_ablation["risk_arena"]["verdicts"]["qubo_l1"]["verdict"],
            "Rationale": f"Turnover {q_stk_orig['annual_turnover_pct']:.0f}%->{q_stk_l1['annual_turnover_pct']:.0f}%, Cost {q_stk_orig['total_cost_drag_pct']:.2f}%->{q_stk_l1['total_cost_drag_pct']:.2f}%; {stk_ablation['risk_arena']['verdicts']['qubo_l1']['reason']}",
        },
        {
            "Module": "Alpha-GPT 3-Gate Factors (ETF)",
            "Layer": "S_t",
            "OOS_Metric": f"Promoted {len(agpt_etf['promoted_factors'])}/{agpt_etf['total_tested']} (Orthogonal IS: {agpt_etf['retained_orthogonal_count']})",
            "Baseline_OOS": "OOS IC > 0.02, ICIR > 0.20, Top-K > 1/N",
            "Zero_Lookahead": "0.0 (PASS)" if zla_audit["module_max_diffs"]["AlphaGPT_FeatureTree"] == 0.0 else "FAIL",
            "Verdict": "PROMOTE" if agpt_etf["promoted_factors"] else "KILL",
            "Rationale": f"Promoted: {agpt_etf['promoted_factors'] or 'None'}",
        },
        {
            "Module": "Alpha-GPT 3-Gate Factors (Stocks*)",
            "Layer": "S_t",
            "OOS_Metric": f"Promoted {len(agpt_stk['promoted_factors'])}/{agpt_stk['total_tested']} (Orthogonal IS: {agpt_stk['retained_orthogonal_count']})",
            "Baseline_OOS": "OOS IC > 0.02, ICIR > 0.20, Top-K > 1/N",
            "Zero_Lookahead": "0.0 (PASS)" if zla_audit["module_max_diffs"]["AlphaGPT_FeatureTree"] == 0.0 else "FAIL",
            "Verdict": "PROMOTE" if agpt_stk["promoted_factors"] else "KILL",
            "Rationale": f"Promoted: {agpt_stk['promoted_factors'] or 'None'}",
        },
        {
            "Module": "V1 Vol Surface CBOE Proxy (ETF)",
            "Layer": "R_t",
            "OOS_Metric": f"Sharpe {v1_m['OOS']['sharpe']:.3f}, MaxDD {v1_m['OOS']['max_dd_pct']:.2f}%, Calmar {v1_m['OOS']['calmar']:.3f}",
            "Baseline_OOS": f"HRP+R_t: Sharpe {base_hrp_risk['OOS']['sharpe']:.3f}, MaxDD {base_hrp_risk['OOS']['max_dd_pct']:.2f}%, Calmar {base_hrp_risk['OOS']['calmar']:.3f}",
            "Zero_Lookahead": "0.0 (PASS)" if zla_audit["module_max_diffs"]["V1_CBOE_Proxy"] == 0.0 else "FAIL",
            "Verdict": v1_verdict,
            "Rationale": f"Delta Sharpe {v1_d_sharpe:+.3f}, Delta MaxDD {v1_d_mdd:+.2f}%, Delta Calmar {v1_d_calmar:+.3f}",
        },
        {
            "Module": "Q2 QHO Fat-Tail Excitation (ETF)",
            "Layer": "R_t",
            "OOS_Metric": f"Sharpe {q2_m['OOS']['sharpe']:.3f}, MaxDD {q2_m['OOS']['max_dd_pct']:.2f}%, Calmar {q2_m['OOS']['calmar']:.3f}",
            "Baseline_OOS": f"HRP+R_t: Sharpe {base_hrp_risk['OOS']['sharpe']:.3f}, MaxDD {base_hrp_risk['OOS']['max_dd_pct']:.2f}%",
            "Zero_Lookahead": "0.0 (PASS)" if zla_audit["module_max_diffs"]["Q2_QHO"] == 0.0 else "FAIL",
            "Verdict": q2_verdict,
            "Rationale": f"Delta Sharpe {q2_d_sharpe:+.3f}, Delta MaxDD {q2_d_mdd:+.2f}%; Corr(Q2,^SKEW)={corr_q2_skew:+.2f}, Corr(Q2,^VVIX)={corr_q2_vvix:+.2f}",
        },
        {
            "Module": "Q3 DTQW Decoherence (ETF)",
            "Layer": "T_t / R_t",
            "OOS_Metric": f"Sharpe {q3_m['OOS']['sharpe']:.3f}, MaxDD {q3_m['OOS']['max_dd_pct']:.2f}%, Calmar {q3_m['OOS']['calmar']:.3f}",
            "Baseline_OOS": f"HRP+R_t: Sharpe {base_hrp_risk['OOS']['sharpe']:.3f}, MaxDD {base_hrp_risk['OOS']['max_dd_pct']:.2f}%",
            "Zero_Lookahead": "0.0 (PASS)" if zla_audit["module_max_diffs"]["Q3_DTQW"] == 0.0 else "FAIL",
            "Verdict": q3_verdict,
            "Rationale": f"Delta Sharpe {q3_d_sharpe:+.3f}, Delta MaxDD {q3_d_mdd:+.2f}%, Delta Calmar {q3_d_calmar:+.3f}",
        },
        {
            "Module": "Q4 QPL vs ATR/BB (ETF)",
            "Layer": "S_t / T_t",
            "OOS_Metric": f"QPL IC {q4_etf['Q4_QPL']['OOS']['mean_ic']:+.4f} (ICIR {q4_etf['Q4_QPL']['OOS']['icir']:+.2f})",
            "Baseline_OOS": f"ATR IC {q4_etf['ATR_Channel']['OOS']['mean_ic']:+.4f} ({q4_etf['ATR_Channel']['OOS']['icir']:+.2f}) | BB IC {q4_etf['Bollinger_Bands']['OOS']['mean_ic']:+.4f} ({q4_etf['Bollinger_Bands']['OOS']['icir']:+.2f})",
            "Zero_Lookahead": "0.0 (PASS)" if zla_audit["module_max_diffs"]["Q4_QPL"] == 0.0 else "FAIL",
            "Verdict": q4_etf["verdict"],
            "Rationale": "Must beat BOTH ATR Channel & Bollinger Bands OOS Rank IC and ICIR",
        },
        {
            "Module": "Q4 QPL vs ATR/BB (Stocks*)",
            "Layer": "S_t / T_t",
            "OOS_Metric": f"QPL IC {q4_stk['Q4_QPL']['OOS']['mean_ic']:+.4f} (ICIR {q4_stk['Q4_QPL']['OOS']['icir']:+.2f})",
            "Baseline_OOS": f"ATR IC {q4_stk['ATR_Channel']['OOS']['mean_ic']:+.4f} ({q4_stk['ATR_Channel']['OOS']['icir']:+.2f}) | BB IC {q4_stk['Bollinger_Bands']['OOS']['mean_ic']:+.4f} ({q4_stk['Bollinger_Bands']['OOS']['icir']:+.2f})",
            "Zero_Lookahead": "0.0 (PASS)" if zla_audit["module_max_diffs"]["Q4_QPL"] == 0.0 else "FAIL",
            "Verdict": q4_stk["verdict"],
            "Rationale": "Must beat BOTH ATR Channel & Bollinger Bands OOS Rank IC and ICIR",
        },
        {
            "Module": "Chanlun Causal Filter (ETF)",
            "Layer": "T_t",
            "OOS_Metric": f"CAGR {cl_etf['metrics']['OOS']['cagr_pct']:+.2f}%, Sharpe {cl_etf['metrics']['OOS']['sharpe']:.3f}, MaxDD {cl_etf['metrics']['OOS']['max_dd_pct']:.2f}%",
            "Baseline_OOS": f"Raw HRP: CAGR {base_hrp_raw['OOS']['cagr_pct']:+.2f}%, Sharpe {base_hrp_raw['OOS']['sharpe']:.3f}, MaxDD {base_hrp_raw['OOS']['max_dd_pct']:.2f}%",
            "Zero_Lookahead": "0.0 (PASS)" if zla_audit["module_max_diffs"]["Chanlun_RightSide"] == 0.0 else "FAIL",
            "Verdict": cl_etf["verdict"],
            "Rationale": f"Delta Sharpe {cl_etf['delta_oos_sharpe']:+.3f}, Delta CAGR {cl_etf['delta_oos_cagr_pct']:+.2f}%, Delta MaxDD {cl_etf['delta_oos_maxdd_pct']:+.2f}%",
        },
        {
            "Module": "Chanlun Causal Filter (Stocks*)",
            "Layer": "T_t",
            "OOS_Metric": f"CAGR {cl_stk['metrics']['OOS']['cagr_pct']:+.2f}%, Sharpe {cl_stk['metrics']['OOS']['sharpe']:.3f}, MaxDD {cl_stk['metrics']['OOS']['max_dd_pct']:.2f}%",
            "Baseline_OOS": f"Raw HRP: CAGR {stk_ablation['raw_arena']['metrics_map']['hrp']['OOS']['cagr_pct']:+.2f}%, Sharpe {stk_ablation['raw_arena']['metrics_map']['hrp']['OOS']['sharpe']:.3f}",
            "Zero_Lookahead": "0.0 (PASS)" if zla_audit["module_max_diffs"]["Chanlun_RightSide"] == 0.0 else "FAIL",
            "Verdict": cl_stk["verdict"],
            "Rationale": f"Delta Sharpe {cl_stk['delta_oos_sharpe']:+.3f}, Delta CAGR {cl_stk['delta_oos_cagr_pct']:+.2f}%, Delta MaxDD {cl_stk['delta_oos_maxdd_pct']:+.2f}%",
        },
    ]

    result = {
        "generated_at": datetime.datetime.now().isoformat(),
        "data_window": f"{start_date} ~ {end_date}",
        "is_period": etf_ablation["is_period"],
        "oos_period": etf_ablation["oos_period"],
        "zero_lookahead_audit": zla_audit,
        "etf_ablation": etf_ablation["ablation_df"].to_dict(orient="records"),
        "stk_ablation": stk_ablation["ablation_df"].to_dict(orient="records"),
        "alpha_gpt_etf": agpt_etf["results_df"].to_dict(orient="records"),
        "alpha_gpt_stk": agpt_stk["results_df"].to_dict(orient="records"),
        "v1_proxy": {
            "metrics": v1_m,
            "baseline_hrp_risk": base_hrp_risk,
            "delta_oos_sharpe": v1_d_sharpe,
            "delta_oos_maxdd_pct": v1_d_mdd,
            "delta_oos_calmar": v1_d_calmar,
            "verdict": v1_verdict,
        },
        "q2_qho": {
            "metrics": q2_m,
            "baseline_hrp_risk": base_hrp_risk,
            "delta_oos_sharpe": q2_d_sharpe,
            "delta_oos_maxdd_pct": q2_d_mdd,
            "delta_oos_calmar": q2_d_calmar,
            "corr_spearman_skew": round(corr_q2_skew, 4) if math.isfinite(corr_q2_skew) else 0.0,
            "corr_spearman_vvix": round(corr_q2_vvix, 4) if math.isfinite(corr_q2_vvix) else 0.0,
            "verdict": q2_verdict,
        },
        "q3_dtqw": {
            "metrics": q3_m,
            "baseline_hrp_risk": base_hrp_risk,
            "delta_oos_sharpe": q3_d_sharpe,
            "delta_oos_maxdd_pct": q3_d_mdd,
            "delta_oos_calmar": q3_d_calmar,
            "verdict": q3_verdict,
        },
        "q4_qpl": {"etf": q4_etf, "stocks": q4_stk},
        "chanlun": {"etf": cl_etf, "stocks": cl_stk},
        "master_verdicts": master_verdicts,
    }

    if save_json:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        PHASE3_CACHE_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    return result


def load_cached_phase3_results() -> dict[str, Any] | None:
    if PHASE3_CACHE_JSON.exists():
        try:
            return json.loads(PHASE3_CACHE_JSON.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None
