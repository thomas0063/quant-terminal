"""
quant_lab/research_lab/ui_subtabs.py — Phase 3 Falsification Lab Sub-Tab Renderer (Inside Tab 10)
=================================================================================================
Mounted cleanly inside existing Tab 10 (`📊 Portfolio Lab & Macro Regime`) — ZERO 12th top-level Tab!
Displays:
- 7-Module 3-Cutoff Random Future Perturbation Zero-Look-Ahead Audit (`max_diff == 0.0`)
- Task 3A: QUBO vs QUBO-L1 Turnover Penalty & Raw A_t vs A_t+R_t Ablation Tables (ETF & Stocks)
- Task 3B: 22-Feature Pine-Compatible Pool & Alpha-GPT 3-Gate Mining Scorecard
- Task 3C: Honest PROMOTE / KILL Verdicts for V1 (CBOE Proxy), Q2 (QHO + SKEW/VVIX complementarity),
           Q3 (DTQW), Q4 (QPL vs ATR & Bollinger Bands), and Strictly Causal Chanlun Filter.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from quant_lab.research_lab.feature_library import FEATURE_CATALOG, has_pynecore_runtime
from quant_lab.research_lab.sandbox_runner import (
    load_cached_phase3_results,
    run_full_phase3_falsification_suite,
)


def render_phase3_research_subtab(lang_key: str = "zh") -> None:
    """Render the Phase 3 Independent Sandbox Falsification Lab as a Sub-Tab inside Tab 10."""
    is_zh = (lang_key == "zh")
    st.markdown(
        "#### 🧪 Phase 3 独立沙盒证伪实验室（QUBO-L1 消融 · Alpha-GPT 三闸门 · V1/Q2/Q3/Q4/缠论）"
        if is_zh else
        "#### 🧪 Phase 3 Independent Falsification Sandbox (QUBO-L1 Ablation · Alpha-GPT 3-Gate · V1/Q2/Q3/Q4/Chanlun)"
    )
    st.caption(
        "全员强制通过 **3 切点随机未来扰动零前视自检（偏差 == 0.0）** 与 **2018–2022 IS → 2023–2026 OOS 扣费盲测**；跑不赢基准或无 OOS 增量的模型一律诚实标为 `KILL`，绝不调参粉饰。"
        if is_zh else
        "Every module is audited by the **3-Cutoff Random Future Perturbation Zero-Look-Ahead Check (`diff == 0.0`)** and blind after-cost **IS (2018–2022) → OOS (2023–2026)** testing. Models without real OOS edge are honestly marked `KILL`."
    )

    c_top1, c_top2, c_top3 = st.columns([1.1, 1.1, 1.4])
    c_top1.metric("离线 Pine 兼容特征数" if is_zh else "Causal Feature Pool", f"{len(FEATURE_CATALOG)}", "Pure Python (PIT)", delta_color="off")
    c_top2.metric("可选 PyneCore 钩子" if is_zh else "Optional PyneCore Hook", "INSTALLED" if has_pynecore_runtime() else "NATIVE FALLBACK", "Zero Heavy Deps", delta_color="off")
    with c_top3:
        confirm_rerun = st.checkbox(
            "🔓 允许全量重算 2018–2026 实盘数据（约 60 秒）" if is_zh else "🔓 Unlock Full 2018–2026 Recompute (~60s)",
            value=False,
            key="p3_chk_confirm_rerun",
        )
        rerun_p3 = st.button(
            "🔬 重新运行全套 Phase 3 实盘历史证伪套件 (Re-Run Full Suite)"
            if is_zh else
            "🔬 Re-Run Full Phase 3 Real-Market Falsification Suite",
            key="p3_btn_rerun_suite",
            disabled=(not confirm_rerun),
            use_container_width=True,
        )

    if rerun_p3 and confirm_rerun:
        with st.spinner("正在执行 7 模块 3 切点零前视审计 + QUBO-L1 消融 + Alpha-GPT + V1/Q2/Q3/Q4/缠论证伪..." if is_zh else "Running 7-module zero-look-ahead audit & full Phase 3 falsification suite..."):
            p3_res = run_full_phase3_falsification_suite(save_json=True)
            st.session_state["qlab_phase3_res"] = p3_res

    p3_res = st.session_state.get("qlab_phase3_res") or load_cached_phase3_results()
    if not p3_res:
        st.info("暂无本地缓存的 Phase 3 证伪结果，请点击上方按钮立即运行。" if is_zh else "No cached Phase 3 results yet. Click the button above to run.")
        return

    st.caption(
        f"📅 数据窗口: `{p3_res.get('data_window', '2018-2026')}` | IS: `{p3_res.get('is_period')}` | OOS: `{p3_res.get('oos_period')}`"
    )

    # 1. Master PROMOTE / KILL Scorecard
    st.markdown("##### 🏆 Phase 3 全员诚实证伪总表 (`PROMOTE / KILL` Master Scorecard)" if is_zh else "##### 🏆 Phase 3 Honest Falsification Master Scorecard (`PROMOTE / KILL`)")
    st.dataframe(pd.DataFrame(p3_res.get("master_verdicts", [])), use_container_width=True, hide_index=True)

    # 2. 7-Module 3-Cutoff Zero-Look-Ahead Audit
    zla = p3_res.get("zero_lookahead_audit", {})
    if zla.get("passed"):
        st.success(
            f"✅ **全员 7 模块 3 切点零前视自检 100% PASS** | 切点: `{', '.join(zla.get('cutoff_dates', []))}` | 全部模块切点前最大偏差均为 **`0.0`**"
            if is_zh else
            f"✅ **All 7 Phase 3 Modules Passed 3-Cutoff Zero-Look-Ahead Audit** | Cutoffs: `{', '.join(zla.get('cutoff_dates', []))}` | Max Diff = **`0.0`**"
        )
    else:
        st.error("❌ Zero-Look-Ahead Audit detected non-zero deviation!")
    with st.expander("🔬 查看 7 模块零前视自检明细表" if is_zh else "🔬 Inspect 7-Module Zero-Look-Ahead Table", expanded=False):
        st.dataframe(pd.DataFrame(zla.get("audit_rows", [])), use_container_width=True, hide_index=True)

    # 3. Task 3A: QUBO vs QUBO-L1 & Raw A_t vs A_t+R_t Ablation
    st.markdown("##### ⚖️ 任务 3A：QUBO vs. QUBO-$L_1$ 换手惩罚与裸配置器 ($A_t$) vs. 叠加双速风控 ($A_t + R_t$) 消融对照" if is_zh else "##### ⚖️ Task 3A: QUBO vs. QUBO-L1 & Raw A_t vs. A_t + R_t Ablation")
    ab_t1, ab_t2 = st.tabs([
        "🌍 主擂台：跨资产 ETF 池 (无幸存者偏差)" if is_zh else "🌍 Primary: Cross-Asset ETFs (Unbiased)",
        "🏢 副擂台：美股蓝筹池 (⚠️ 含幸存者偏差)" if is_zh else "🏢 Secondary: US Stocks (⚠️ Survivorship Bias)",
    ])
    with ab_t1:
        st.dataframe(pd.DataFrame(p3_res.get("etf_ablation", [])), use_container_width=True, hide_index=True)
    with ab_t2:
        st.dataframe(pd.DataFrame(p3_res.get("stk_ablation", [])), use_container_width=True, hide_index=True)

    # 4. Task 3B: Alpha-GPT Three-Gate Cross-Sectional Factor Mining
    st.markdown("##### 🧬 任务 3B：Alpha-GPT 三闸门横截面因子挖掘（仅 IS 选优 → OOS 盲测）" if is_zh else "##### 🧬 Task 3B: Alpha-GPT Three-Gate Cross-Sectional Factor Mining (IS Screen → OOS Blind)")
    ag_t1, ag_t2 = st.tabs([
        "🌍 ETF 池 Alpha-GPT 盲测" if is_zh else "🌍 ETF Pool Alpha-GPT",
        "🏢 美股池 Alpha-GPT 盲测 (⚠️ 幸存者偏差)" if is_zh else "🏢 US Stock Pool Alpha-GPT",
    ])
    with ag_t1:
        st.dataframe(pd.DataFrame(p3_res.get("alpha_gpt_etf", [])), use_container_width=True, hide_index=True)
    with ag_t2:
        st.dataframe(pd.DataFrame(p3_res.get("alpha_gpt_stk", [])), use_container_width=True, hide_index=True)

    # 5. Task 3C: Q4 QPL vs ATR/BB & Q2-V1 Complementarity Details
    q4_e = p3_res.get("q4_qpl", {}).get("etf", {})
    q4_s = p3_res.get("q4_qpl", {}).get("stocks", {})
    q2_info = p3_res.get("q2_qho", {})
    with st.expander("⚛️ 任务 3C 细节：Q4 量子能级 vs ATR/布林带 Rank IC 对照 & Q2-V1 尾部互补相关性" if is_zh else "⚛️ Task 3C Details: Q4 QPL vs ATR/BB & Q2-V1 Tail Complementarity", expanded=False):
        st.caption(
            f"🔗 **Q2 (QHO 统计肥尾) vs V1 (隐含尾部) Spearman 相关性**：`Corr(Q2, ^SKEW) = {q2_info.get('corr_spearman_skew', 0.0):+.4f}` | `Corr(Q2, ^VVIX) = {q2_info.get('corr_spearman_vvix', 0.0):+.4f}`"
        )
        q4_rows = []
        for pool_lbl, q4_obj in [("ETF (Unbiased)", q4_e), ("US Stocks*", q4_s)]:
            for m_nm in ("Q4_QPL", "ATR_Channel", "Bollinger_Bands"):
                d_m = q4_obj.get(m_nm, {})
                q4_rows.append({
                    "Pool": pool_lbl,
                    "Model": m_nm,
                    "IS Rank IC": d_m.get("IS", {}).get("mean_ic", 0.0),
                    "IS ICIR": d_m.get("IS", {}).get("icir", 0.0),
                    "OOS Rank IC": d_m.get("OOS", {}).get("mean_ic", 0.0),
                    "OOS ICIR": d_m.get("OOS", {}).get("icir", 0.0),
                    "Q4 Verdict": q4_obj.get("verdict", "KILL") if m_nm == "Q4_QPL" else "BASELINE",
                })
        st.dataframe(pd.DataFrame(q4_rows), use_container_width=True, hide_index=True)
