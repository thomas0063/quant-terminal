"""
quant_lab/phase4_lab/ui_options_upgrade.py — Phase 4 In-Place Tab 7 Upgrade UI
==============================================================================
Mounted directly inside existing Tab [7] (Black-Scholes & Options Desk) via ONE clean hook —
ZERO 12th top-level Tab! Provides 3 structured institutional sub-tabs:
1. 🌊 V1 Live Volatility Surface & Gamma-Vega Desk (Moomoo BYOK -> yfinance auto-fallback + daily snapshots)
2. ⚛️ Q5 / QAOA / QAE Quantum Research Lab (Pure NumPy exact statevector, zero PennyLane bloat)
3. ⚡ Hotpath Profiler & Accelerator (`fast-anything` cProfile audit + `FAST_ANYTHING_DISABLE=1` status)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from quant_lab.phase4_lab.live_vol_surface import (
    fetch_live_vol_surface,
    load_vol_surface_snapshots,
    save_vol_surface_snapshot,
)
from quant_lab.phase4_lab.profiler_and_accel import (
    has_rust_hotpath_ext,
    has_rust_toolchain,
    is_acceleration_disabled,
    run_hotpath_profile_and_blind_audit,
)
from quant_lab.phase4_lab.quantum_lab import (
    has_pennylane_runtime,
    keith_meyer_quantum_volatility,
    quantum_binomial_option_price,
    run_qae_vs_mc_convergence_demo,
    run_qaoa_portfolio_demo,
)
from quant_lab.research_lab.vol_surface import (
    compute_forward_volatility,
    compute_surface_three_factors,
    decompose_surface_exposures,
)


def render_phase4_options_and_quantum_section(engine: Any, lang_key: str = "zh") -> None:
    """In-place Phase 4 upgrade mounted cleanly at the bottom of existing Tab 7 (Black-Scholes)."""
    is_zh = (lang_key == "zh")
    st.markdown("---")
    st.markdown(
        "#### 🚀 Phase 4 进阶衍生品曲面、量子科研对照与热点加速实验室 (V1 Live Surface · Q5/QAOA/QAE · Fast-Anything)"
        if is_zh else
        "#### 🚀 Phase 4 Live Vol Surface, Quantum Research Lab & Hotpath Accelerator"
    )

    p4_t1, p4_t2, p4_t3 = st.tabs([
        "🌊 V1 实时期权波动率曲面 & Gamma-Vega 敞口台" if is_zh else "🌊 V1 Live Vol Surface & Gamma-Vega Desk",
        "⚛️ Q5 / QAOA / QAE 零依赖量子科研 Lab" if is_zh else "⚛️ Q5 / QAOA / QAE Quantum Research Lab",
        "⚡ 热点性能剖析与无损加速 (`fast-anything`)" if is_zh else "⚡ Hotpath Profiler & Accelerator (`fast-anything`)",
    ])

    # ==================================================================
    # SUB-TAB 1: Module V1 Live Option Volatility Surface & Snapshots
    # ==================================================================
    with p4_t1:
        st.caption(
            "直接复用 Phase 3 验真曲面公式库（`vol_surface.py`），通过会话级 `get_data_provider()` 优先调用 Moomoo BYOK 实时期权链，无凭证或 401/429 时无感自动降级至 `yfinance`；内置脏报价过滤器（剔除 bid<=0、宽价差、低流动性与异常 IV）并支持每日无密钥曲面快照本地落盘。"
            if is_zh else
            "Reuses verified `vol_surface.py` formulas via session-scoped `get_data_provider()` (Moomoo BYOK first -> seamless `yfinance` fallback), strict dirty-quote filtering, and credential-free daily snapshot persistence."
        )

        default_sym = "SPY" if getattr(engine, "is_malaysia", False) else str(getattr(engine, "ticker", "SPY"))
        vc1, vc2, vc3 = st.columns([1.2, 1.2, 1.3])
        surf_sym = vc1.text_input(
            "美股/ETF 期权标的（如 SPY / NVDA / AAPL）" if is_zh else "US Equity / ETF Symbol (e.g. SPY, NVDA, AAPL)",
            value=default_sym,
            key="p4_v1_sym_in",
        )
        unlock_live = vc2.checkbox(
            "🔓 允许实时拉取期权链" if is_zh else "🔓 Enable Live Option Chain Fetch",
            value=False,
            key="p4_v1_unlock_chk",
        )
        run_live_v1 = vc3.button(
            "📡 抓取实时曲面并计算 L / RR / BF / 远期波动率" if is_zh else "📡 Fetch Live Surface (L / RR / BF / Forward Vol)",
            key="p4_v1_btn_fetch",
            disabled=(not unlock_live),
            use_container_width=True,
        )

        if run_live_v1 and unlock_live:
            with st.spinner("正在经由 DataProvider 获取近月/次月期权链并过滤脏报价..." if is_zh else "Fetching front/back option chains via DataProvider & filtering dirty quotes..."):
                spot_use = float(getattr(engine, "price", 100.0)) if surf_sym.strip().upper() == str(getattr(engine, "ticker", "")).upper() else 100.0
                if spot_use == 100.0:
                    try:
                        from quant_lab.data_provider import get_data_provider
                        snap_q = get_data_provider().get_quote_snapshot(surf_sym)
                        if snap_q.get("price") and float(snap_q["price"]) > 0:
                            spot_use = float(snap_q["price"])
                    except Exception:
                        pass
                res_v1 = fetch_live_vol_surface(
                    symbol=surf_sym,
                    spot=spot_use,
                    rf=float(getattr(engine, "rf", 0.04)),
                )
                st.session_state["p4_live_v1_res"] = res_v1

        res_v1 = st.session_state.get("p4_live_v1_res")
        if res_v1:
            if not res_v1.get("ok"):
                st.warning(f"⚠️ {res_v1.get('reason', 'Unable to extract live surface.')}")
            else:
                if res_v1.get("fallback_notice"):
                    st.info(f"🔄 {res_v1['fallback_notice']}")
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("水平项 Level (50Δ ATM)", f"{res_v1['level']*100:.2f}%", f"Front: {res_v1['expiry_front']}", delta_color="off")
                k2.metric("偏度项 25Δ Skew (RR)", f"{res_v1['risk_reversal']*100:+.2f}%", f"25ΔC {res_v1['sigma_call_25d']*100:.1f}% - 25ΔP {res_v1['sigma_put_25d']*100:.1f}%", delta_color="off")
                k3.metric("曲率项 Curvature (BF)", f"{res_v1['butterfly']*100:+.2f}%", "Wing Convexity", delta_color="off")
                fwd = res_v1.get("forward_vol_info") or {}
                if fwd.get("calendar_inverted"):
                    k4.metric("远期波动率 (Forward Vol)", "⚠️ 期限倒挂", "Total Variance Inverted", delta_color="inverse")
                elif fwd.get("forward_vol") is not None:
                    k4.metric("远期波动率 (T1→T2)", f"{fwd['forward_vol']*100:.2f}%", f"Back: {res_v1.get('expiry_back')}", delta_color="off")
                else:
                    k4.metric("远期波动率 (Forward Vol)", "N/A", "Single Expiry Only", delta_color="off")

                save_chk = st.checkbox("💾 确认保存今日无密钥曲面快照至本地缓存" if is_zh else "💾 Confirm Save Daily Credential-Free Snapshot", value=False, key="p4_v1_save_chk")
                if st.button("📥 保存今日 V1 波动率曲面快照 (Save PIT Snapshot)", key="p4_v1_btn_save", disabled=(not save_chk)):
                    saved_p = save_vol_surface_snapshot(res_v1)
                    st.success(f"✅ 已保存无密钥每日曲面快照至 `{saved_p.name}`（已受 `.gitignore` 屏蔽）。" if is_zh else f"✅ Saved credential-free daily snapshot `{saved_p.name}` (git-ignored).")

        # Interactive Gamma-Vega & Surface Factor Exposure Calculator (always available offline!)
        with st.container(border=True):
            st.markdown("##### 🧮 交互式 Gamma–Vega 联动与曲面三因子敞口分解器 ($B_L, B_{RR}, B_{BF}$, Net Gamma)" if is_zh else "##### 🧮 Interactive Gamma–Vega & Surface Factor Exposure Decomposer")
            gc1, gc2, gc3, gc4 = st.columns(4)
            s_in = gc1.number_input("Spot S", value=100.0, min_value=1.0, key="p4_gv_s")
            t_in = gc2.number_input("Expiry T (Years)", value=0.25, min_value=0.01, max_value=3.0, step=0.05, key="p4_gv_t")
            sp_in = gc3.number_input("25Δ Put IV (%)", value=26.0, min_value=5.0, max_value=200.0, key="p4_gv_sp") / 100.0
            sa_in = gc4.number_input("50Δ ATM IV (%)", value=20.0, min_value=5.0, max_value=200.0, key="p4_gv_sa") / 100.0
            gc5, gc6, gc7, gc8 = st.columns(4)
            sc_in = gc5.number_input("25Δ Call IV (%)", value=22.0, min_value=5.0, max_value=200.0, key="p4_gv_sc") / 100.0
            preset_pkg = gc6.selectbox("预设组合结构" if is_zh else "Package Preset", options=["Long Risk Reversal (-100, 0, +100)", "Long Butterfly (+50, -100, +50)", "Long Straddle (0, +100, 0)"], index=0, key="p4_gv_preset")
            if preset_pkg.startswith("Long Risk"):
                u_p, u_a, u_c = -100.0, 0.0, 100.0
            elif preset_pkg.startswith("Long Butterfly"):
                u_p, u_a, u_c = 50.0, -100.0, 50.0
            else:
                u_p, u_a, u_c = 0.0, 100.0, 0.0

            sf_live = compute_surface_three_factors(sp_in, sa_in, sc_in)
            dec_live = decompose_surface_exposures(s_in, t_in, sp_in, sa_in, sc_in, u_p, u_a, u_c)
            gc7.metric("因子敞口 (B_L / B_RR / B_BF)", f"{dec_live['B_L']:+.0f} / {dec_live['B_RR']:+.0f} / {dec_live['B_BF']:+.0f}", f"RR={sf_live['risk_reversal']*100:+.1f}% | BF={sf_live['butterfly']*100:+.1f}%", delta_color="off")
            gc8.metric("精确隐含 Net Gamma", f"{dec_live['net_gamma']:+.2f}", "Gamma = 100*u / (S^2*σ*T)", delta_color="off")

        snaps_df = load_vol_surface_snapshots()
        if not snaps_df.empty:
            with st.expander(f"🗂️ 本地已沉淀每日波动率曲面快照库 ({len(snaps_df)} 条)" if is_zh else f"🗂️ Local PIT Vol Surface Snapshots ({len(snaps_df)} records)", expanded=False):
                st.dataframe(snaps_df, use_container_width=True, hide_index=True)

    # ==================================================================
    # SUB-TAB 2: Zero-Dependency Q5 / QAOA / QAE Quantum Research Lab
    # ==================================================================
    with p4_t2:
        st.info(
            "🔬 **前沿科研演示声明**：本模块基于纯 NumPy 精确态矢量模拟器（$N \\le 10$ 比特，零 `PennyLane` 重依赖，可选运行时钩子：`PennyLane Installed = "
            + str(has_pennylane_runtime())
            + "`），**仅作量子金融算法原理与收敛性教学对照，生产定价与风控均运行经典向量化引擎**。"
            if is_zh else
            f"🔬 **Frontier Research Demo Only**: Pure NumPy exact statevector engine (N <= 10 qubits, zero heavy SDK bloat; optional `PennyLane` installed = `{has_pennylane_runtime()}`). Production pricing & risk continue running vectorized classical kernels."
        )

        # 2A. Module Q5 Quantum Binomial vs. Classical BS & Keith Meyer Quantum Volatility
        st.markdown("##### 1️⃣ 模块 Q5：多步量子二项式定价 ($C_0^N$) vs. Black-Scholes & Keith Meyer 量子波动率" if is_zh else "##### 1️⃣ Module Q5: Quantum Binomial Pricing vs. Black-Scholes & Keith Meyer Volatility")
        q5_c1, q5_c2, q5_c3 = st.columns(3)
        q5_steps = q5_c1.slider("量子步数 N (Explicit 2^N Tensor Trace when N<=10)" if is_zh else "Quantum Steps N", 4, 10, 8, 1, key="p4_q5_steps")
        q5_x1 = q5_c2.slider("Bloch 向量分量 x1 (Keith Meyer)" if is_zh else "Bloch Component x1", 0.05, 0.60, 0.25, 0.05, key="p4_q5_x1")
        q5_res = quantum_binomial_option_price(spot=100.0, strike=100.0, t_years=0.5, rf=0.04, sigma=0.25, steps=q5_steps, is_call=True)
        km_vol = keith_meyer_quantum_volatility(x0=0.02, x1=q5_x1, x2=0.10, x3=0.05, t_years=1.0)
        q5_c3.metric("Keith Meyer 量子波动率 σ", f"{km_vol*100:.2f}%", "ln(1+x0+||x||)^(1/t)", delta_color="off")

        q5_m1, q5_m2, q5_m3, q5_m4 = st.columns(4)
        q5_m1.metric(f"量子二项式价格 (N={q5_steps})", f"${q5_res['quantum_price']:.4f}", q5_res["method"], delta_color="off")
        q5_m2.metric("经典 Black-Scholes 精确价", f"${q5_res['bs_price']:.4f}", f"Diff: ${q5_res['abs_diff']:.4f}", delta_color="off")
        q5_m3.metric("相对偏差", f"{q5_res['rel_diff_pct']:.2f}%", "Converges O(1/N) -> BS", delta_color="off")
        q5_m4.metric("单步密度矩阵迹 / 纯度", f"tr={q5_res['trace_rho_step']:.2f}", f"purity={q5_res['purity_rho_step']:.3f}", delta_color="off")

        # 2B. QAOA Small-Qubit Portfolio Demo & QAE Convergence Scaling (fast deterministic cached run)
        q_col_l, q_col_r = st.columns(2)
        with q_col_l:
            st.markdown("##### 2️⃣ QAOA 交替演化小比特组合优化 ($N=5$ 资产, $p=2$)" if is_zh else "##### 2️⃣ QAOA Alternating Evolution Portfolio Demo (N=5, p=2)")
            mu_demo = np.array([0.14, 0.11, 0.08, 0.16, 0.05])
            cov_demo = np.array([
                [0.040, 0.012, 0.005, 0.018, 0.002],
                [0.012, 0.032, 0.004, 0.010, 0.003],
                [0.005, 0.004, 0.025, 0.004, 0.001],
                [0.018, 0.010, 0.004, 0.055, 0.002],
                [0.002, 0.003, 0.001, 0.002, 0.015],
            ])
            qaoa_res = run_qaoa_portfolio_demo(mu_demo, cov_demo, budget_k=3, p_layers=2, seed=42)
            st.caption(
                f"精确基态 `{qaoa_res['exact_ground_bitstring']}` (E=`{qaoa_res['exact_ground_energy']:.4f}`) | "
                f"QAOA 最优测量 `{qaoa_res['qaoa_best_feasible_bitstring']}` (E=`{qaoa_res['qaoa_best_feasible_energy']:.4f}`) | "
                f"经典 SA E=`{qaoa_res['classical_sa_energy']:.4f}` | **近似比 (Approximation Ratio) = `{qaoa_res['approx_ratio_measured']:.4f}`**"
            )
            st.dataframe(pd.DataFrame(qaoa_res["top5_states"]), use_container_width=True, hide_index=True)

        with q_col_r:
            st.markdown("##### 3️⃣ 量子振幅估计 (QAE $O(1/M)$) vs. 经典 MC ($O(1/\\sqrt{M})$)" if is_zh else "##### 3️⃣ Quantum Amplitude Estimation O(1/M) vs. Classical MC O(1/sqrt(M))")
            qae_res = run_qae_vs_mc_convergence_demo(seed=42)
            st.caption(
                f"实测对数斜率：经典 MC = **`{qae_res['mc_loglog_slope']:.3f}`** (理论 `-0.50`) vs. 理想 QAE = **`{qae_res['qae_loglog_slope']:.3f}`** (理论 `-1.00`) — 清晰展示二次加速"
            )
            qae_df = pd.DataFrame(qae_res["convergence_rows"])
            fig_qae = go.Figure()
            fig_qae.add_trace(go.Scatter(x=qae_df["Oracle_Queries_M"], y=qae_df["Classical_MC_RMSE ($)"], mode="lines+markers", name="Classical MC RMSE ~ O(1/sqrt(M))", line=dict(color="#f59e0b", width=2.4)))
            fig_qae.add_trace(go.Scatter(x=qae_df["Oracle_Queries_M"], y=qae_df["QAE_Modal_Error ($)"], mode="lines+markers", name="Ideal QAE Error ~ O(1/M)", line=dict(color="#22d3ee", width=2.6)))
            fig_qae.update_layout(
                xaxis_type="log", yaxis_type="log",
                xaxis_title="Oracle Queries (M)", yaxis_title="Pricing Error ($)",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#94a3b8"), height=290, margin=dict(l=10, r=10, t=20, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=-0.35, xanchor="center", x=0.5),
            )
            st.plotly_chart(fig_qae, use_container_width=True)

    # ==================================================================
    # SUB-TAB 3: Task 4A Hotpath Profiler & Lossless Accelerator
    # ==================================================================
    with p4_t3:
        st.caption(
            "吸收 `EL4CTEO/fast-anything` 工程纪律：先 `cProfile` 真剖析热点 → 纯 NumPy/SciPy 向量化核无损加速（附可选 Rust/PyO3 源码脚手架 `quant_lab/phase4_lab/rust_hotpath_template/`）→ 每第 5 组留出样本盲检一致性 `< 1e-10` → 支持 `FAST_ANYTHING_DISABLE=1` 一键无损回退。"
            if is_zh else
            "Implements the `EL4CTEO/fast-anything` discipline: `cProfile` hotspot discovery -> lossless vectorized acceleration kernels (plus ready-to-compile optional Rust/PyO3 scaffold) -> every-5th-sample blind consistency check `< 1e-10` -> `FAST_ANYTHING_DISABLE=1` instant fallback."
        )
        h1, h2, h3 = st.columns(3)
        h1.metric("当前加速后端" if is_zh else "Active Accelerator", "Rust PyO3" if has_rust_hotpath_ext() else "NumPy Vectorized", f"rustc: {has_rust_toolchain()}", delta_color="off")
        h2.metric("FAST_ANYTHING_DISABLE", "1 (FALLBACK)" if is_acceleration_disabled() else "0 (ACCELERATED)", "Lossless Toggle", delta_color="off")
        with h3:
            run_prof = st.checkbox("🔓 运行实时热点剖析与盲检 (~0.5s)" if is_zh else "🔓 Run Live Profiler & Blind Audit (~0.5s)", value=False, key="p4_prof_chk")
        if run_prof:
            prof_res = run_hotpath_profile_and_blind_audit(seed=2026)
            st.session_state["p4_prof_res"] = prof_res
        prof_res = st.session_state.get("p4_prof_res")
        if prof_res:
            st.dataframe(pd.DataFrame(prof_res["benchmarks"]), use_container_width=True, hide_index=True)
            if prof_res["all_blind_passed"]:
                st.success(f"✅ 每第 5 组留出盲检（共 {prof_res['blind_samples_tested']} 组）全项误差 < 1e-10，与基准实现数值严格等价！" if is_zh else f"✅ All {prof_res['blind_samples_tested']} blind holdout checks passed (< 1e-10 max error)!")
            with st.expander("🔍 查看 `cProfile` 热点原始剖析摘要" if is_zh else "🔍 View Raw `cProfile` Hotspot Excerpt", expanded=False):
                code_fn = getattr(st, "code", st.markdown)
                code_fn(prof_res["cprofile_excerpt"])
