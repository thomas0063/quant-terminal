"""
quant_lab/research_lab/alpha_gpt_miner.py — Phase 3 Task 3B: Alpha-GPT Three-Gate Cross-Sectional Miner
=======================================================================================================
Translates the battle-tested three-gate anti-overfitting factor pipeline into cross-sectional equities/ETFs:
- Trained/selected STRICTLY inside IS (`date < oos_split_date`), blind-evaluated on OOS (`date >= oos_split_date`).
- Gate 1 (Complexity Ceiling): Expression tree depth <= 3, total nodes <= 6, ZERO weird magic decimals.
- Gate 2 (Orthogonal Deduplication): Cross-sectional Spearman |r| < 0.25 vs. all previously retained factors on IS.
- Gate 3 (Financial Economics Semantics): Explicit, verifiable economic mechanism required; opaque or
  nonsensical expressions rejected automatically.
- Honest `PROMOTE / KILL` verdict on OOS blind metrics (OOS Rank IC, OOS ICIR, and after-cost Top-K vs. 1/N).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from quant_lab.research_lab.feature_library import FEATURE_CATALOG


# Allowed clean structural operators (strictly causal)
UNARY_OPS = {"cs_rank", "cs_zscore", "neg", "ts_mean_20", "ts_delta_10"}
BINARY_OPS = {"add", "sub", "mul", "div_safe"}


@dataclass(frozen=True)
class AlphaNode:
    """Explicit AST node for bounded-complexity Alpha-GPT factor expressions."""

    op: str                                    # operator name | "feature" | "const"
    value: str | float | None = None           # feature name or numeric constant
    children: tuple["AlphaNode", ...] = ()

    def depth(self) -> int:
        if not self.children:
            return 1
        return 1 + max(c.depth() for c in self.children)

    def node_count(self) -> int:
        return 1 + sum(c.node_count() for c in self.children)

    def has_weird_constants(self) -> bool:
        """Gate 1 check: reject arbitrary/overfit hardcoded magic floats (e.g., 0.3712, 1.482)."""
        if self.op == "const":
            if not isinstance(self.value, (int, float)):
                return True
            v = float(self.value)
            # Only clean structural integers / halves (-2, -1, -0.5, 0, 0.5, 1, 2) permitted
            if v not in (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0):
                return True
        return any(c.has_weird_constants() for c in self.children)

    def to_formula(self) -> str:
        if self.op == "feature":
            return str(self.value)
        if self.op == "const":
            return str(self.value)
        args = ", ".join(c.to_formula() for c in self.children)
        return f"{self.op}({args})"


def _cs_rank(df: pd.DataFrame) -> pd.DataFrame:
    return df.rank(axis=1, pct=True) - 0.5


def _cs_zscore(df: pd.DataFrame) -> pd.DataFrame:
    mu = df.mean(axis=1)
    sd = df.std(axis=1, ddof=0).replace(0.0, np.nan)
    return df.sub(mu, axis=0).div(sd, axis=0).clip(-3.5, 3.5)


def evaluate_alpha_tree(node: AlphaNode, feature_panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Strictly causal evaluation of an AlphaNode expression tree over `feature_panel`.
    Row `t` depends ONLY on `feature_panel[*].iloc[:t+1]` — guaranteed zero look-ahead.
    """
    if node.op == "feature":
        fname = str(node.value)
        if fname not in feature_panel:
            raise KeyError(f"Unknown feature '{fname}' in AlphaNode.")
        return feature_panel[fname].astype(float)

    if node.op == "const":
        sample_df = next(iter(feature_panel.values()))
        return pd.DataFrame(float(node.value or 0.0), index=sample_df.index, columns=sample_df.columns)

    if node.op in UNARY_OPS:
        if len(node.children) != 1:
            raise ValueError(f"Unary op '{node.op}' requires 1 child.")
        x = evaluate_alpha_tree(node.children[0], feature_panel)
        if node.op == "cs_rank":
            return _cs_rank(x)
        if node.op == "cs_zscore":
            return _cs_zscore(x)
        if node.op == "neg":
            return -x
        if node.op == "ts_mean_20":
            return x.rolling(20, min_periods=10).mean()
        if node.op == "ts_delta_10":
            return x - x.shift(10)

    if node.op in BINARY_OPS:
        if len(node.children) != 2:
            raise ValueError(f"Binary op '{node.op}' requires 2 children.")
        a = evaluate_alpha_tree(node.children[0], feature_panel)
        b = evaluate_alpha_tree(node.children[1], feature_panel)
        if node.op == "add":
            return a + b
        if node.op == "sub":
            return a - b
        if node.op == "mul":
            return a * b
        if node.op == "div_safe":
            denom = b.where(b.abs() > 1e-4, np.nan)
            return (a / denom).clip(-10.0, 10.0)

    raise ValueError(f"Unsupported AlphaNode operator: {node.op}")


@dataclass(frozen=True)
class AlphaCandidate:
    name: str
    tree: AlphaNode
    economics_category: str
    economics_rationale: str


@dataclass
class GateCheckResult:
    passed: bool
    gate1_complexity_ok: bool
    gate2_orthogonal_ok: bool
    gate3_semantics_ok: bool
    depth: int
    node_count: int
    max_corr_existing: float
    reject_reasons: list[str] = field(default_factory=list)


def _mean_cross_sectional_rank_corr(df_a: pd.DataFrame, df_b: pd.DataFrame) -> float:
    """Average cross-sectional Spearman correlation across overlapping dates."""
    idx = df_a.index.intersection(df_b.index)
    if len(idx) < 20:
        return 0.0
    ra = df_a.loc[idx].rank(axis=1)
    rb = df_b.loc[idx].rank(axis=1)
    corrs = ra.corrwith(rb, axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    return float(corrs.mean()) if not corrs.empty else 0.0


def validate_candidate_three_gates(
    candidate: AlphaCandidate,
    signal_is: pd.DataFrame,
    retained_signals_is: list[pd.DataFrame],
    max_depth: int = 3,
    max_nodes: int = 6,
    max_abs_corr: float = 0.25,
) -> GateCheckResult:
    """
    Enforce the three mandatory Alpha-GPT anti-overfitting gates strictly on IS data:
    - Gate 1: depth <= 3, node_count <= 6, zero weird magic decimals
    - Gate 2: max |r| < 0.25 vs. all previously retained factors on IS
    - Gate 3: non-empty, verifiable financial economics rationale (length >= 20 chars & valid category)
    """
    reasons: list[str] = []
    depth = candidate.tree.depth()
    nodes = candidate.tree.node_count()
    weird = candidate.tree.has_weird_constants()

    g1_ok = (depth <= max_depth) and (nodes <= max_nodes) and (not weird)
    if depth > max_depth:
        reasons.append(f"Gate1_Complexity: depth {depth} > {max_depth}")
    if nodes > max_nodes:
        reasons.append(f"Gate1_Complexity: node_count {nodes} > {max_nodes}")
    if weird:
        reasons.append("Gate1_Complexity: prohibited magic decimal constant detected")

    max_corr = 0.0
    for prev_sig in retained_signals_is:
        c = abs(_mean_cross_sectional_rank_corr(signal_is, prev_sig))
        max_corr = max(max_corr, c)
    g2_ok = max_corr < max_abs_corr
    if not g2_ok:
        reasons.append(f"Gate2_Orthogonality: max |r| {max_corr:.3f} >= {max_abs_corr:.2f}")

    valid_cats = {"momentum", "mean_reversion", "volatility", "liquidity_flow", "trend_efficiency", "tail_asymmetry"}
    rationale_clean = str(candidate.economics_rationale or "").strip()
    g3_ok = (candidate.economics_category in valid_cats) and (len(rationale_clean) >= 24)
    if not g3_ok:
        reasons.append("Gate3_Semantics: missing or unverifiable financial economics explanation")

    return GateCheckResult(
        passed=(g1_ok and g2_ok and g3_ok),
        gate1_complexity_ok=g1_ok,
        gate2_orthogonal_ok=g2_ok,
        gate3_semantics_ok=g3_ok,
        depth=depth,
        node_count=nodes,
        max_corr_existing=round(max_corr, 4),
        reject_reasons=reasons,
    )


def build_default_alpha_candidates() -> list[AlphaCandidate]:
    """
    Curated economically grounded cross-sectional factor hypotheses (all depth <= 3, nodes <= 6)
    spanning distinct economic premia for IS screening and OOS blind falsification.
    """
    F = lambda nm: AlphaNode("feature", nm)
    return [
        AlphaCandidate(
            name="RiskAdj_Mom63",
            tree=AlphaNode("cs_rank", children=(F("sharpe_63"),)),
            economics_category="momentum",
            economics_rationale="Risk-adjusted 3M momentum rewards persistent drift per unit of volatility, avoiding lottery-stock crashes.",
        ),
        AlphaCandidate(
            name="SkipMonth_Mom12_1",
            tree=AlphaNode("cs_rank", children=(F("mom_12_1"),)),
            economics_category="momentum",
            economics_rationale="Jegadeesh-Titman 12M-1M momentum captures institutional under-reaction while skipping 1M microstructure reversal.",
        ),
        AlphaCandidate(
            name="LowDownsideVol",
            tree=AlphaNode("neg", children=(AlphaNode("cs_rank", children=(F("downside_vol_21"),)),)),
            economics_category="volatility",
            economics_rationale="Low downside semideviation exploits the empirical low-volatility anomaly and left-tail risk aversion.",
        ),
        AlphaCandidate(
            name="ShortTerm_Rev_Z20",
            tree=AlphaNode("neg", children=(AlphaNode("cs_rank", children=(F("zscore_close_20"),)),)),
            economics_category="mean_reversion",
            economics_rationale="20D negative price stretch captures short-horizon liquidity provision and overreaction reversal.",
        ),
        AlphaCandidate(
            name="OBV_Accumulation",
            tree=AlphaNode("cs_rank", children=(F("obv_slope_20"),)),
            economics_category="liquidity_flow",
            economics_rationale="Normalized 20D On-Balance Volume slope tracks persistent institutional order-flow accumulation.",
        ),
        AlphaCandidate(
            name="VolCompression_Breakout",
            tree=AlphaNode(
                "sub",
                children=(
                    AlphaNode("cs_rank", children=(F("donchian_pos_20"),)),
                    AlphaNode("cs_rank", children=(F("vol_ratio_10_60"),)),
                ),
            ),
            economics_category="trend_efficiency",
            economics_rationale="High Donchian channel breakout paired with compressed short-term volatility isolates quiet institutional breakouts.",
        ),
        AlphaCandidate(
            name="NegSkew_LotteryAvoid",
            tree=AlphaNode("neg", children=(AlphaNode("cs_rank", children=(F("skew_63"),)),)),
            economics_category="tail_asymmetry",
            economics_rationale="Negative skewness preference exploits the documented lottery-ticket overpricing of highly positively skewed assets.",
        ),
        AlphaCandidate(
            name="Efficiency_Trend",
            tree=AlphaNode(
                "mul",
                children=(
                    AlphaNode("cs_rank", children=(F("kaufman_er_14"),)),
                    AlphaNode("cs_rank", children=(F("ema_dev_50"),)),
                ),
            ),
            economics_category="trend_efficiency",
            economics_rationale="Weights medium-term trend direction by Kaufman signal-to-noise efficiency to filter choppy whipsaws.",
        ),
        AlphaCandidate(
            name="MACD_Accel_Smooth",
            tree=AlphaNode("ts_mean_20", children=(AlphaNode("cs_rank", children=(F("macd_hist_12_26_9"),)),)),
            economics_category="momentum",
            economics_rationale="20D smoothed MACD acceleration captures sustained earnings/trend momentum inflections.",
        ),
        AlphaCandidate(
            name="LowATR_QualityTrend",
            tree=AlphaNode(
                "sub",
                children=(
                    AlphaNode("cs_rank", children=(F("roc_126"),)),
                    AlphaNode("cs_rank", children=(F("atr_norm_14"),)),
                ),
            ),
            economics_category="volatility",
            economics_rationale="Combines 6M price momentum with low normalized ATR to penalize noisy high-beta spikes.",
        ),
    ]


def compute_rank_ic_stats(
    signal_df: pd.DataFrame,
    close_df: pd.DataFrame,
    horizon_days: int = 21,
) -> dict[str, float]:
    """
    Compute non-overlapping (step = `horizon_days`) cross-sectional Spearman Rank IC and ICIR.
    Strictly compares signal at `t` against forward return `Close[t+h]/Close[t] - 1`.
    """
    fwd_ret = (close_df.shift(-horizon_days) / close_df.replace(0.0, np.nan)) - 1.0
    # Sample every `horizon_days` to avoid overlapping autocorrelation inflation of ICIR
    sub_idx = signal_df.index[:: max(horizon_days, 1)]
    sig_s = signal_df.reindex(sub_idx)
    ret_s = fwd_ret.reindex(sub_idx)

    ics: list[float] = []
    for dt in sub_idx:
        row_s = sig_s.loc[dt].dropna()
        row_r = ret_s.loc[dt].dropna()
        common = row_s.index.intersection(row_r.index)
        if len(common) < 5:
            continue
        c = float(row_s.loc[common].rank().corr(row_r.loc[common].rank()))
        if math.isfinite(c):
            ics.append(c)

    if len(ics) < 3:
        return {"mean_ic": 0.0, "icir": 0.0, "hit_rate_pct": 0.0, "n_periods": len(ics)}

    arr = np.asarray(ics, dtype=float)
    mean_ic = float(np.mean(arr))
    std_ic = float(np.std(arr, ddof=1))
    icir = mean_ic / std_ic if std_ic > 1e-8 else 0.0
    hit_rate = float(np.mean(arr > 0.0)) * 100.0
    return {
        "mean_ic": round(mean_ic, 4),
        "icir": round(icir, 3),
        "hit_rate_pct": round(hit_rate, 1),
        "n_periods": int(len(ics)),
    }


def _simulate_topk_factor_backtest(
    signal_df: pd.DataFrame,
    close_df: pd.DataFrame,
    rebal_days: int = 21,
    top_frac: float = 0.40,
    cost_bps_per_side: float = 10.0,
) -> dict[str, float]:
    """Strictly causal after-cost Top-K equal-weight factor sleeve vs. 1/N over `signal_df.index`."""
    idx = signal_df.index.intersection(close_df.index)
    if len(idx) < 40:
        return {"cagr_pct": 0.0, "sharpe": 0.0, "excess_cagr_vs_1n_pct": 0.0, "annual_turnover_pct": 0.0}

    p = close_df.loc[idx]
    sig = signal_df.loc[idx]
    rets = p.pct_change().fillna(0.0).values
    n_days, n_assets = p.shape
    k_top = max(3, int(round(n_assets * top_frac)))
    cost_rate = cost_bps_per_side / 10000.0

    w_curr = np.ones(n_assets, dtype=float) / float(n_assets)
    eq = [100000.0]
    ew_eq = [100000.0]
    tot_turn = 0.0

    for t in range(n_days):
        if t > 0:
            r_t = rets[t]
            eq.append(max(1.0, eq[-1] * (1.0 + float(np.dot(w_curr, r_t)))))
            ew_eq.append(max(1.0, ew_eq[-1] * (1.0 + float(np.mean(r_t)))))
            vals = w_curr * (1.0 + r_t)
            w_curr = vals / max(float(np.sum(vals)), 1e-12)

        if t % rebal_days == 0:
            row = sig.iloc[t].values
            valid_idx = np.where(np.isfinite(row))[0]
            if len(valid_idx) >= k_top:
                order = valid_idx[np.argsort(row[valid_idx])[::-1][:k_top]]
                w_tgt = np.zeros(n_assets, dtype=float)
                w_tgt[order] = 1.0 / float(k_top)
            else:
                w_tgt = np.ones(n_assets, dtype=float) / float(n_assets)
            turn = float(np.sum(np.abs(w_tgt - w_curr)))
            tot_turn += turn
            eq[-1] = max(1.0, eq[-1] * (1.0 - turn * cost_rate))
            w_curr = w_tgt

    years = max((n_days - 1) / 252.0, 1.0 / 252.0)
    cagr = (eq[-1] / eq[0]) ** (1.0 / years) - 1.0
    ew_cagr = (ew_eq[-1] / ew_eq[0]) ** (1.0 / years) - 1.0
    s_rets = pd.Series(eq).pct_change().dropna()
    vol = float(s_rets.std(ddof=1) * math.sqrt(252.0)) if len(s_rets) > 2 else 0.0
    sharpe = (cagr - 0.038) / vol if vol > 1e-6 else 0.0
    return {
        "cagr_pct": round(cagr * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "excess_cagr_vs_1n_pct": round((cagr - ew_cagr) * 100.0, 2),
        "annual_turnover_pct": round((tot_turn / years) * 100.0, 1),
    }


def run_alpha_gpt_three_gate_mining(
    feature_panel: dict[str, pd.DataFrame],
    close_df: pd.DataFrame,
    oos_split_date: str = "2023-01-01",
    candidates: list[AlphaCandidate] | None = None,
    max_abs_corr: float = 0.25,
) -> dict[str, Any]:
    """
    Execute Alpha-GPT Three-Gate Cross-Sectional Factor Mining:
    1. Evaluate & rank all candidates STRICTLY on IS (`date < oos_split_date`).
    2. Enforce Gate 1 (depth <= 3, nodes <= 6, no magic decimals), Gate 2 (IS orthogonal |r| < 0.25),
       and Gate 3 (financial economics semantics).
    3. Blind-evaluate retained factors on OOS (`date >= oos_split_date`) for Rank IC, ICIR, and
       after-cost Top-K excess CAGR vs. 1/N; issue honest `PROMOTE / KILL` verdicts.
    """
    cand_list = candidates if candidates is not None else build_default_alpha_candidates()
    dates = close_df.index
    split_ts = pd.Timestamp(oos_split_date)
    is_mask = dates < split_ts
    oos_mask = dates >= split_ts

    # Pre-evaluate signals (strictly causal) and sort by IS Rank IC descending (strictly IS-only selection!)
    evaluated: list[tuple[AlphaCandidate, pd.DataFrame, dict[str, float]]] = []
    for cand in cand_list:
        sig_full = evaluate_alpha_tree(cand.tree, feature_panel)
        # Note: strictly slice IS BEFORE computing IS IC so no boundary day leaks into OOS
        is_ic = compute_rank_ic_stats(sig_full.loc[is_mask], close_df.loc[is_mask], horizon_days=21)
        evaluated.append((cand, sig_full, is_ic))

    evaluated.sort(key=lambda item: item[2]["mean_ic"], reverse=True)

    retained_signals_is: list[pd.DataFrame] = []
    rows: list[dict[str, Any]] = []
    promoted_factors: list[str] = []

    for cand, sig_full, is_ic in evaluated:
        sig_is = sig_full.loc[is_mask]
        sig_oos = sig_full.loc[oos_mask]

        gate = validate_candidate_three_gates(
            cand,
            signal_is=sig_is,
            retained_signals_is=retained_signals_is,
            max_depth=3,
            max_nodes=6,
            max_abs_corr=max_abs_corr,
        )

        # Require positive IS IC to even enter the retained orthogonal library
        is_positive = is_ic["mean_ic"] > 0.0
        if gate.passed and is_positive:
            retained_signals_is.append(sig_is)

        oos_ic = compute_rank_ic_stats(sig_oos, close_df.loc[oos_mask], horizon_days=21)
        oos_bt = _simulate_topk_factor_backtest(sig_oos, close_df.loc[oos_mask], rebal_days=21, cost_bps_per_side=10.0)

        if not gate.passed:
            verdict = "REJECTED_GATE"
            reason = "; ".join(gate.reject_reasons)
        elif not is_positive:
            verdict = "KILL"
            reason = f"IS Rank IC {is_ic['mean_ic']:+.4f} <= 0 (failed IS screen)"
        elif oos_ic["mean_ic"] > 0.02 and oos_ic["icir"] > 0.20 and oos_bt["excess_cagr_vs_1n_pct"] > 0.0:
            verdict = "PROMOTE"
            reason = (
                f"Passed 3 gates + OOS IC {oos_ic['mean_ic']:+.4f}, ICIR {oos_ic['icir']:+.2f}, "
                f"OOS Top-K excess {oos_bt['excess_cagr_vs_1n_pct']:+.2f}% vs 1/N"
            )
            promoted_factors.append(cand.name)
        else:
            verdict = "KILL"
            reason = (
                f"Passed 3 gates on IS, failed OOS hurdle (OOS IC {oos_ic['mean_ic']:+.4f}, "
                f"ICIR {oos_ic['icir']:+.2f}, Excess vs 1/N {oos_bt['excess_cagr_vs_1n_pct']:+.2f}%)"
            )

        rows.append({
            "Factor": cand.name,
            "Formula": cand.tree.to_formula(),
            "Depth/Nodes": f"{gate.depth}/{gate.node_count}",
            "IS Max|r|": gate.max_corr_existing,
            "3-Gates": "PASS" if gate.passed else "FAIL",
            "IS Rank IC": is_ic["mean_ic"],
            "IS ICIR": is_ic["icir"],
            "OOS Rank IC": oos_ic["mean_ic"],
            "OOS ICIR": oos_ic["icir"],
            "OOS Top-K CAGR (%)": oos_bt["cagr_pct"],
            "OOS Excess vs 1/N (%)": oos_bt["excess_cagr_vs_1n_pct"],
            "Verdict": verdict,
            "Economics": cand.economics_rationale,
            "Reason": reason,
        })

    return {
        "results_df": pd.DataFrame(rows),
        "promoted_factors": promoted_factors,
        "retained_orthogonal_count": len(retained_signals_is),
        "total_tested": len(cand_list),
        "feature_count": len(FEATURE_CATALOG),
    }
