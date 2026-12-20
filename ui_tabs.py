"""
quant_lab/ui_tabs.py — Standalone Streamlit UI Tabs for Module D1 & Phase 1
===========================================================================
Mounted via minimal 2-line hooks inside `app.py` to keep the 9,790-line main app clean:
1. `render_moomoo_byok_tab(lang_key)` -> Tab [10] `🔌 Data Source & Moomoo API`
2. `render_portfolio_lab_tab(lang_key)` -> Tab [11] `📊 Portfolio Lab & Macro Regime`
"""

from __future__ import annotations

import datetime
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from quant_lab.data_provider import (
    CBOE_MACRO_INDICES,
    SESSION_KEY_CONN_INFO,
    SESSION_KEY_QUOTA_GUARD,
    HybridMoomooDataProvider,
    activate_moomoo_session,
    get_data_provider,
    wipe_moomoo_session_credentials,
)
from quant_lab.macro_regime import (
    compute_macro_regime_snapshot,
    get_upcoming_macro_events,
    load_risk_config,
)
from quant_lab.moomoo_client import (
    ALLOWED_SCOPE,
    DEFAULT_MOOMOO_BASE_URL,
    MoomooCredentials,
    has_cryptography_support,
    sanitize_sensitive_text,
)
from quant_lab.optimizers import has_dwave_backend
from quant_lab.pipeline import (
    ARENA_STRATEGIES,
    ARENA_STRATEGIES_WITH_L1,
    ETF_CROSS_ASSET_UNIVERSE,
    US_SELECTED_STOCK_UNIVERSE,
    run_walk_forward_arena,
    run_zero_lookahead_perturbation_check,
)
from quant_lab.research_lab.ui_subtabs import render_phase3_research_subtab


def _perm_badge(status: str) -> str:
    s = str(status or "UNKNOWN").upper()
    if any(k in s for k in ("REALTIME", "LV1", "LV2", "ENABLED", "ACTIVE", "OK")):
        return f"🟢 {s}"
    if any(k in s for k in ("DELAY", "BMP", "LIMITED")):
        return f"🟡 {s}"
    return f"🔴 {s}"


def render_moomoo_byok_tab(lang_key: str = "zh") -> None:
    """Module D1 Independent Tab: Open-Source Safe BYOK Moomoo OpenAPI Dual-Source Hub."""
    is_zh = (lang_key == "zh")
    st.markdown(
        "### 🔌 数据源管理与 Moomoo OpenAPI BYOK 只读安全接入 (Data Source & Moomoo API)"
        if is_zh else
        "### 🔌 Data Source & Moomoo OpenAPI BYOK Hub (Physical Read-Only `quote:read`)"
    )
    st.caption(
        "开源零泄密双源架构：默认零门槛免费 `yfinance` 公开模式；可选填入个人 Moomoo 云端 REST 只读凭证，仅保存在当前浏览器会话内存 `st.session_state`，绝不落盘、绝不跨会话共享、绝无下单接口。"
        if is_zh else
        "Open-source zero-leak dual-source architecture: defaults to free `yfinance` Public Mode. Optional Moomoo Cloud REST credentials live ONLY in your ephemeral `st.session_state` (zero disk write, zero cross-session sharing, physical `quote:read` only)."
    )

    provider = get_data_provider()
    is_byok = isinstance(provider, HybridMoomooDataProvider)
    conn_info = st.session_state.get(SESSION_KEY_CONN_INFO)

    # Top Mode Status Cards
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "当前数据源模式 (Active Mode)" if is_zh else "Active Data Mode",
        "🚀 Moomoo BYOK" if is_byok else "🌐 Public yfinance",
        "Hybrid Dual-Source" if is_byok else "Zero-Login Free Mode",
        delta_color="normal" if is_byok else "off",
    )
    c2.metric(
        "物理权限范围 (API Scope)" if is_zh else "Physical Scope Lock",
        ALLOWED_SCOPE,
        "Read-Only (Zero Order API)" if not is_zh else "物理只读（零下单接口）",
        delta_color="normal",
    )
    quota_guard = bool(st.session_state.get(SESSION_KEY_QUOTA_GUARD, True))
    c3.metric(
        "历史 K 线防爆额度保护" if is_zh else "History Quota Guard",
        "🛡️ ON" if quota_guard else "⚠️ OFF",
        "Bulk & CBOE -> yfinance",
        delta_color="normal" if quota_guard else "inverse",
    )
    rem_q = (conn_info or {}).get("quota", {}).get("remaining_quota", "N/A")
    tot_q = (conn_info or {}).get("quota", {}).get("total_quota", "N/A")
    c4.metric(
        "Moomoo 30D 历史额度" if is_zh else "Moomoo 30D K-Line Quota",
        f"{rem_q}" if rem_q != "N/A" else "N/A",
        f"Total: {tot_q}" if tot_q != "N/A" else ("未连接" if is_zh else "Not Connected"),
        delta_color="off",
    )

    st.markdown("---")
    left_col, right_col = st.columns([1.35, 1.0])

    with left_col:
        with st.container(border=True):
            st.markdown(
                "#### 🔐 配置个人 Moomoo 云端 REST 只读凭证（无需安装 OpenD）"
                if is_zh else
                "#### 🔐 Configure Personal Moomoo Cloud REST Credentials (No OpenD Required)"
            )
            auth_choice = st.radio(
                "鉴权方式 (Authentication Method)" if is_zh else "Authentication Method",
                options=[
                    "🔑 OAuth 2.1 短期只读 Access Token（公网部署默认推荐）" if is_zh else "🔑 OAuth 2.1 Short-Lived Access Token (Public Cloud Recommended)",
                    "🔏 AppKey + Ed25519 / RSA-SHA256 私钥签名（本地自用可选）" if is_zh else "🔏 AppKey + Ed25519 / RSA-SHA256 Private Key Signature (Local Optional)",
                ],
                key="qlab_mm_auth_radio",
            )
            use_oauth = auth_choice.startswith("🔑")

            base_url_in = st.text_input(
                "Moomoo Cloud REST Base URL",
                value=DEFAULT_MOOMOO_BASE_URL,
                key="qlab_mm_base_url",
            )
            protect_toggle = st.checkbox(
                "🛡️ 开启防爆历史 K 线额度保护（批量历史回测与 ^VIX/^VIX3M/^SKEW/^VVIX 强制路由至 yfinance + 本地缓存，默认开启）"
                if is_zh else
                "🛡️ Protect Moomoo History K-Line Quota (Route bulk backtests & CBOE macro indices ^VIX/^VIX3M/^SKEW/^VVIX to yfinance + cache)",
                value=bool(st.session_state.get(SESSION_KEY_QUOTA_GUARD, True)),
                key="qlab_mm_quota_guard_chk",
            )
            st.session_state[SESSION_KEY_QUOTA_GUARD] = bool(protect_toggle)

            token_in = ""
            app_key_in = ""
            pem_in = ""
            if use_oauth:
                token_in = st.text_input(
                    "OAuth 2.1 只读 Access Token (`quote:read`)" if is_zh else "OAuth 2.1 Read-Only Access Token (`quote:read`)",
                    value="",
                    type="password",
                    placeholder="mm_oauth_readonly_...",
                    key="qlab_mm_oauth_tok_input",
                )
            else:
                crypto_ok = has_cryptography_support()
                if not crypto_ok:
                    st.warning(
                        "⚠️ 当前运行环境未安装 `cryptography` 包，已自动禁用私钥签名模式；请切换至 **OAuth 2.1 短期只读 Token** 模式（全站其他功能不受任何影响）。"
                        if is_zh else
                        "⚠️ `cryptography` package is not installed in this runtime. Private key signature mode is disabled; please switch to **OAuth 2.1 Access Token** mode (the rest of the app runs unaffected)."
                    )
                app_key_in = st.text_input(
                    "Moomoo AppKey",
                    value="",
                    type="password",
                    disabled=(not crypto_ok),
                    key="qlab_mm_appkey_input",
                )
                text_area_fn = getattr(st, "text_area", st.text_input)
                pem_in = text_area_fn(
                    "Ed25519 / RSA-SHA256 私钥 PEM（仅驻留内存，关闭网页即销毁）" if is_zh else "Ed25519 / RSA-SHA256 Private Key PEM (RAM-Only)",
                    value="",
                    key="qlab_mm_pem_input",
                )

            b1, b2 = st.columns(2)
            with b1:
                connect_disabled = (not use_oauth) and (not has_cryptography_support())
                if st.button(
                    "🔍 测试连接并检测行情权限与额度 (Test Connection)" if is_zh else "🔍 Test Connection & Permissions",
                    key="qlab_mm_btn_connect",
                    disabled=connect_disabled,
                    use_container_width=True,
                ):
                    try:
                        creds = MoomooCredentials(
                            auth_mode="oauth_token" if use_oauth else "app_key_signature",
                            access_token=token_in,
                            app_key=app_key_in,
                            private_key_pem=pem_in,
                            base_url=base_url_in,
                            scope=ALLOWED_SCOPE,
                        )
                        res = activate_moomoo_session(
                            creds,
                            session_state=st.session_state,
                            protect_history_quota=protect_toggle,
                        )
                        st.success(
                            "✅ Moomoo 只读连接校验成功！已切换为本会话专属双源混合增强模式。"
                            if is_zh else
                            "✅ Moomoo read-only handshake succeeded! Hybrid BYOK mode active for this session."
                        )
                        conn_info = res
                    except Exception as exc:
                        safe_err = sanitize_sensitive_text(str(exc), (token_in, app_key_in, pem_in))
                        st.warning(
                            f"⚠️ Moomoo 连接校验未通过（已脱敏）：{safe_err}。系统已无感回退至免费 `yfinance` 公开模式，整站功能正常可用。"
                            if is_zh else
                            f"⚠️ Moomoo handshake failed (sanitized): {safe_err}. Gracefully staying on Public `yfinance` mode."
                        )
            with b2:
                if st.button(
                    "🗑️ 断开并一键销毁内存凭证 (Disconnect & Wipe)" if is_zh else "🗑️ Disconnect & Wipe Memory Credentials",
                    key="qlab_mm_btn_wipe",
                    use_container_width=True,
                ):
                    wipe_moomoo_session_credentials(st.session_state)
                    conn_info = None
                    st.info(
                        "🧹 已彻底清空当前会话内存中的所有 Moomoo Token / 私钥与客户端实例，已回归 `yfinance` 公开模式。"
                        if is_zh else
                        "🧹 All in-memory Moomoo tokens, keys, and clients have been wiped. Reverted to Public `yfinance` mode."
                    )

    with right_col:
        with st.container(border=True):
            st.markdown("#### 🚦 实时权限灯与双源路由表 (Permissions & Routing)" if is_zh else "#### 🚦 Live Permissions & Dual-Source Routing")
            if conn_info and isinstance(conn_info, dict):
                perms = conn_info.get("permissions", {})
                quota = conn_info.get("quota", {})
                st.markdown(f"- **🇺🇸 US Equities (`quote:read`)**: {_perm_badge(perms.get('us_quote', 'UNKNOWN'))}")
                st.markdown(f"- **🇲🇾 Bursa Malaysia (`quote:read`)**: {_perm_badge(perms.get('my_quote', 'UNKNOWN'))}")
                st.markdown(f"- **🎯 US Options Chain (`quote:read`)**: {_perm_badge(perms.get('us_options', 'UNKNOWN'))}")
                st.markdown(
                    f"- **📊 30D History K-Line Quota**: `{quota.get('remaining_quota', 0)} / {quota.get('total_quota', 0)}` remaining"
                )
            else:
                st.info(
                    "当前处于 **Public Mode（默认免登录公开模式）**：所有访客均可直接免费使用 `yfinance` 实时估值与组合实验室。"
                    if is_zh else
                    "Currently in **Public Mode**: all visitors have zero-login access via free `yfinance` + local cache."
                )

            routing_df = pd.DataFrame([
                {
                    "Data Type" if not is_zh else "数据类型": "单股快照 / 精确复权 / 财报 / 期权链" if is_zh else "Snapshot / Adj Quotes / Fundamentals / Options",
                    "Public Mode": "yfinance",
                    "BYOK Mode": "Moomoo REST -> auto-fallback yfinance",
                },
                {
                    "Data Type" if not is_zh else "数据类型": "多资产批量历史回测 (Walk-Forward)" if is_zh else "Bulk Historical Backtests",
                    "Public Mode": "yfinance + cache",
                    "BYOK Mode": "yfinance + cache (Quota Protected)",
                },
                {
                    "Data Type" if not is_zh else "数据类型": f"CBOE 宏观指数 ({', '.join(sorted(list(CBOE_MACRO_INDICES))[:4])})" if is_zh else "CBOE Macro Indices (^VIX, ^VIX3M, ^SKEW, ^VVIX)",
                    "Public Mode": "yfinance + cache",
                    "BYOK Mode": "yfinance + cache (Always)",
                },
            ])
            st.dataframe(routing_df, use_container_width=True, hide_index=True)

        with st.container(border=True):
            st.markdown("#### 🛡️ 开源 4 条安全死线证明 (Open-Source Zero-Leak Audit)" if is_zh else "#### 🛡️ 4 Open-Source Security Redlines")
            st.markdown(
                "- **① 会话隔离**：凭证与客户端仅存当前访客 `st.session_state`，严禁进入 `@st.cache_resource` / `@st.cache_data` 或全局变量。\n"
                "- **② 零落盘**：前端输入的 Token/私钥绝不写入磁盘、SQLite、`.env`、URL 或日志。\n"
                "- **③ 异常脱敏**：所有 HTTP/网络报错自动屏蔽 `Authorization` 请求头与密钥子串。\n"
                "- **④ 物理只读**：全库严格锁定 `quote:read`，零下单/改单/撤单代码。"
                if is_zh else
                "- **1. Session Isolation**: Credentials stay exclusively in visitor `st.session_state`; zero global cache contamination.\n"
                "- **2. Zero Disk Write**: Never persisted to files, SQLite, `.env`, URLs, or logs.\n"
                "- **3. Header/Key Scrubbing**: All HTTP/API errors auto-redact Bearer tokens, signatures, and PEM keys.\n"
                "- **4. Physical Read-Only**: Locked to `quote:read`; zero order placement/modify/cancel endpoints exist."
            )


def render_portfolio_lab_tab(lang_key: str = "zh") -> None:
    """Phase 1 Independent Tab: 4-Layer Pipeline, Q1 QUBO Arena, Macro Regime & Beta/Alpha Attribution."""
    is_zh = (lang_key == "zh")
    st.markdown(
        "### 📊 多资产组合实验室、宏观 Regime 监控与 Q1 量子退火大擂台 (Portfolio Lab & Macro Regime)"
        if is_zh else
        "### 📊 Portfolio Lab, Macro Regime Monitor & Q1 QUBO Walk-Forward Arena"
    )
    st.caption(
        "基于 FinRL-Trading 四层可插拔权重流水线 w_t = R_t(T_t(A_t(S_t(X<=t)))) 与 riskaware.yaml 双速风控：在严格零前视、扣佣金+滑点、IS/OOS 盲测下，将 QUBO 模拟退火、Ledoit-Wolf 收缩 Markowitz、风险平价 (ERC)、HRP 与 1/N 朴素等权及 SPY 基准同台证伪。"
        if is_zh else
        "Built on the FinRL-Trading 4-layer weight pipeline w_t = R_t(T_t(A_t(S_t(X<=t)))) + declarative riskaware.yaml dual-speed risk control. Honest after-cost IS/OOS Walk-Forward falsification of QUBO, Shrunk Markowitz, Risk Parity, and HRP against BOTH Naive 1/N and SPY."
    )

    risk_cfg = load_risk_config()
    provider = get_data_provider()

    # ------------------------------------------------------------------
    # Section 1: Macro Regime Monitor & FOMC / CPI / NFP Event Countdown
    # ------------------------------------------------------------------
    st.markdown("#### 🌐 宏观 Regime 双速风控雷达与 FOMC / CPI / 非农倒计时" if is_zh else "#### 🌐 Macro Regime Dual-Speed Radar & FOMC / CPI / NFP Countdown")
    mc_left, mc_right = st.columns([1.25, 1.0])

    with mc_left:
        with st.container(border=True):
            today_str = datetime.date.today().isoformat()
            start_macro = (datetime.date.today() - datetime.timedelta(days=420)).isoformat()
            spy_df = provider.get_macro_index("SPY", start=start_macro, end=today_str)
            vix_df = provider.get_macro_index("^VIX", start=start_macro, end=today_str)
            if not spy_df.empty and "Close" in spy_df.columns:
                macro_snap = compute_macro_regime_snapshot(
                    spy_df["Close"],
                    vix_df["Close"] if (not vix_df.empty and "Close" in vix_df.columns) else None,
                    risk_cfg=risk_cfg,
                )
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("宏观组合状态 (Regime)" if is_zh else "Combined Regime", macro_snap["combined_regime"], f"Slow: {macro_snap['slow_regime']}", delta_color="off")
                k2.metric("VIX 恐慌指数" if is_zh else "CBOE VIX", f"{macro_snap['vix_level']:.2f}", f"1Y Pct: {macro_snap['vix_percentile_1y']:.0f}%", delta_color="inverse" if macro_snap["vix_level"] >= 22 else "normal")
                k3.metric("SPY vs 26W MA", f"{macro_snap['spy_26w_dist_pct']:+.1f}%", f"3D Shock: {macro_snap['spy_3d_ret_pct']:+.1f}%", delta_color="normal" if macro_snap["spy_above_26w_ma"] else "inverse")
                k4.metric("双速目标风险敞口" if is_zh else "Risk Exposure Cap", f"{macro_snap['exposure_multiplier']*100:.0f}%", "riskaware.yaml", delta_color="off")
            else:
                st.info("暂无实时宏观指数缓存，点击下方按钮执行回测将自动拉取并更新。" if is_zh else "Macro data cache empty; run the arena below to refresh.")

    with mc_right:
        with st.container(border=True):
            st.markdown("##### 📅 重大宏观事件倒计时 (FOMC / CPI / NFP)" if is_zh else "##### 📅 Upcoming High-Impact Macro Calendar")
            ev_df = pd.DataFrame(get_upcoming_macro_events(limit=5))
            st.dataframe(ev_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    sub_arena, sub_p3 = st.tabs([
        "🥊 多资产组合大擂台 & Raw A_t / R_t 消融 (Phase 1 + Task 3A)" if is_zh else "🥊 Portfolio Walk-Forward Arena & Ablation (Phase 1 + Task 3A)",
        "🧪 Phase 3 沙盒证伪实验室 (Alpha-GPT · V1 · Q2–Q4 · 缠论)" if is_zh else "🧪 Phase 3 Falsification Lab (Alpha-GPT · V1 · Q2–Q4 · Chanlun)",
    ])

    with sub_p3:
        render_phase3_research_subtab(lang_key=lang_key)

    with sub_arena:
        # ------------------------------------------------------------------
        # Section 2: 7-Strategy Walk-Forward IS/OOS Arena + Ablation + 3-Cutoff Check
        # ------------------------------------------------------------------
        st.markdown("#### 🥊 七方案样本外盲测大擂台（含 QUBO-L1 换手惩罚 & 裸配置器 vs 双速风控消融）" if is_zh else "#### 🥊 7-Strategy Walk-Forward IS/OOS Arena (incl. QUBO-L1 & Raw A_t vs. A_t+R_t Ablation)")

        ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.6, 0.85, 0.85, 1.05])
        with ctrl1:
            univ_opt = st.radio(
                "选择测试资产池（主擂台为无幸存者偏差跨资产 ETF 池）" if is_zh else "Select Arena Universe (Primary = Survivor-Bias-Free Cross-Asset ETFs)",
                options=[
                    "🌍 主擂台：跨资产 ETF 池 (11 ETFs — 无幸存者偏差)" if is_zh else "🌍 Primary: Cross-Asset ETF Pool (11 ETFs — Survivor-Bias-Free)",
                    "🏢 副擂台：美股精选蓝筹池 (12 Stocks — ⚠️ 含幸存者偏差披露)" if is_zh else "🏢 Secondary: US Selected Stocks (12 Stocks — ⚠️ Survivorship Bias Disclosed)",
                ],
                key="qlab_arena_univ_radio",
            )
            is_etf_pool = univ_opt.startswith("🌍")
        with ctrl2:
            start_yr = st.selectbox("回测起始年份" if is_zh else "Start Year", options=["2018-01-01", "2019-01-01", "2020-01-01"], index=0, key="qlab_start_yr")
        with ctrl3:
            oos_split = st.selectbox("样本外 OOS 切分日" if is_zh else "OOS Split Date", options=["2023-01-01", "2024-01-01"], index=0, key="qlab_oos_split")
        with ctrl4:
            overlay_mode = st.radio(
                "消融对照模式 (Ablation)" if is_zh else "Overlay Ablation",
                options=[
                    "🛡️ A_t + 双速风控 R_t" if is_zh else "🛡️ A_t + Dual-Speed R_t",
                    "⚡ 裸配置器 Raw A_t" if is_zh else "⚡ Raw A_t (No Overlay)",
                ],
                key="qlab_ablation_radio",
            )
            use_overlay = overlay_mode.startswith("🛡️")

        if not is_etf_pool:
            st.warning(
                "⚠️ **幸存者偏差显式披露 (Survivorship Bias Disclosure)**：美股精选蓝筹池由当前存续的头部公司构成，天然隐含幸存者偏差，其收益不可直接与全市场历史指数等量齐观；请以【主擂台：跨资产 ETF 池】作为核心风控与优化器晋级裁决依据！"
                if is_zh else
                "⚠️ **Survivorship Bias Disclosure**: The US Selected Stock Pool consists of today's surviving large-cap leaders and inherently reflects survivorship bias. Use the **Primary Cross-Asset ETF Pool** as the unbiased falsification benchmark!"
            )

        btn_a, btn_b = st.columns([1.2, 1.0])
        run_arena_clicked = btn_a.button(
            "🚀 运行 7 方案 Walk-Forward 扣费大擂台 (含 QUBO-L1)" if is_zh else "🚀 Run 7-Strategy After-Cost IS/OOS Arena (incl. QUBO-L1)",
            key="qlab_btn_run_arena",
            use_container_width=True,
        )
        run_zla_clicked = btn_b.button(
            "🔬 运行 3 切点随机未来扰动零前视自检 (3-Cutoff Look-Ahead Audit)" if is_zh else "🔬 Run 3-Cutoff Future Perturbation Zero-Look-Ahead Audit",
            key="qlab_btn_run_zla",
            use_container_width=True,
        )

        syms_active = list(ETF_CROSS_ASSET_UNIVERSE if is_etf_pool else US_SELECTED_STOCK_UNIVERSE)
        cache_state_key = f"qlab_arena_res_{'etf' if is_etf_pool else 'stk'}_{start_yr}_{oos_split}_{'ov' if use_overlay else 'raw'}"
        zla_state_key = f"qlab_zla_res_{'etf' if is_etf_pool else 'stk'}"

        if run_arena_clicked or run_zla_clicked:
            end_str = datetime.date.today().isoformat()
            with st.spinner("正在拉取/读取本地缓存多资产日线行情并执行四层权重流水线..." if is_zh else "Loading cached multi-asset history & running 4-layer weight pipeline..."):
                prices_df = provider.get_multi_asset_close(syms_active, start=start_yr, end=end_str, purpose="backtest")
                spy_df_a = provider.get_macro_index("SPY", start=start_yr, end=end_str)
                vix_df_a = provider.get_macro_index("^VIX", start=start_yr, end=end_str)
                spy_s = spy_df_a["Close"] if (not spy_df_a.empty and "Close" in spy_df_a.columns) else None
                vix_s = vix_df_a["Close"] if (not vix_df_a.empty and "Close" in vix_df_a.columns) else None

                if prices_df.empty or len(prices_df) < 200:
                    st.error("历史数据不足或网络不可用，无法运行回测。请检查网络后重试。" if is_zh else "Insufficient historical data to run Walk-Forward arena.")
                else:
                    if run_arena_clicked:
                        arena_res = run_walk_forward_arena(
                            prices_df=prices_df,
                            spy_series=spy_s,
                            vix_series=vix_s,
                            universe_name="Cross-Asset ETF Pool (Survivor-Bias-Free)" if is_etf_pool else "US Selected Stock Pool (Survivorship Bias Disclosed)",
                            has_survivorship_bias=not is_etf_pool,
                            oos_split_date=oos_split,
                            risk_cfg=risk_cfg,
                            include_qubo_l1=True,
                            enable_timing_overlay=use_overlay,
                            enable_risk_overlay=use_overlay,
                        )
                        st.session_state[cache_state_key] = arena_res
                    if run_zla_clicked:
                        zla_res = run_zero_lookahead_perturbation_check(
                            prices_df=prices_df,
                            spy_series=spy_s,
                            vix_series=vix_s,
                            strategies=["qubo", "qubo_l1", "shrunk_markowitz", "risk_parity", "hrp", "equal_weight", "spy_benchmark"],
                            risk_cfg=risk_cfg,
                        )
                        st.session_state[zla_state_key] = zla_res

        zla_out = st.session_state.get(zla_state_key)
        if zla_out:
            if zla_out["passed"]:
                st.success(
                    f"✅ **3 切点随机未来扰动零前视自检 100% PASS** | 切点前权重最大偏差 = `{zla_out['global_max_weight_diff']:.1f}`，净值最大偏差 = `{zla_out['global_max_equity_diff']:.1f}`"
                    if is_zh else
                    f"✅ **3-Cutoff Future Perturbation Zero-Look-Ahead Audit PASSED** | Max Weight Diff = `{zla_out['global_max_weight_diff']:.1f}`, Max Equity Diff = `{zla_out['global_max_equity_diff']:.1f}`"
                )
            else:
                st.error("❌ Zero-Look-Ahead Audit FAILED! Potential future data leakage detected.")
            st.dataframe(pd.DataFrame(zla_out["cutoffs"]), use_container_width=True, hide_index=True)

        arena_out = st.session_state.get(cache_state_key)
        if arena_out:
            st.caption(
                f"📅 **IS 样本内区间**: `{arena_out['is_period']}` | **OOS 样本外盲测区间**: `{arena_out['oos_period']}` | "
                f"**消融模式**: `{arena_out.get('overlay_mode', 'A_t + T_t + R_t')}` | "
                f"**QUBO 求解后端**: `{arena_out['qubo_backend']}` (`dwave-samplers` Installed: `{has_dwave_backend()}`) | "
                f"**扣费标准**: 佣金 `5 bps` + 滑点 `5 bps`（单边 `10 bps`）"
            )
            st.dataframe(arena_out["summary_df"].drop(columns=["Key"], errors="ignore"), use_container_width=True, hide_index=True)

            # Interactive Equity Curve & Beta vs Alpha Attribution Charts
            c_ch1, c_ch2 = st.columns([1.35, 1.0])
            active_strats = ARENA_STRATEGIES_WITH_L1 if "qubo_l1" in arena_out["equity_curves_oos"].columns else ARENA_STRATEGIES
            with c_ch1:
                fig_oos = go.Figure()
                eq_oos_df = arena_out["equity_curves_oos"]
                palette = {
                    "qubo": ("#ec4899", 2.4, "solid"),
                    "qubo_l1": ("#22d3ee", 2.8, "solid"),
                    "shrunk_markowitz": ("#38bdf8", 2.0, "solid"),
                    "risk_parity": ("#10b981", 2.2, "solid"),
                    "hrp": ("#a855f7", 2.2, "solid"),
                    "equal_weight": ("#f59e0b", 2.4, "dash"),
                    "spy_benchmark": ("#94a3b8", 2.0, "dot"),
                }
                for sk, disp in active_strats:
                    if sk in eq_oos_df.columns:
                        col_hex, wid, dash_st = palette[sk]
                        fig_oos.add_trace(go.Scatter(
                            x=eq_oos_df.index,
                            y=eq_oos_df[sk],
                            mode="lines",
                            name=disp,
                            line=dict(color=col_hex, width=wid, dash=dash_st),
                        ))
                fig_oos.update_layout(
                    title=dict(text="📈 样本外 OOS 扣费净值曲线 (Rebased to $100k)" if is_zh else "📈 OOS After-Cost Net Equity Curves ($100k Rebased)", font=dict(color="#ffffff", size=13)),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#94a3b8"),
                    height=370,
                    margin=dict(l=10, r=10, t=40, b=10),
                    legend=dict(orientation="h", yanchor="bottom", y=-0.32, xanchor="center", x=0.5),
                )
                st.plotly_chart(fig_oos, use_container_width=True)

            with c_ch2:
                attr_rows = []
                for sk, disp in active_strats:
                    m_o = arena_out["metrics_map"][sk]["OOS"]
                    attr_rows.append({
                        "Strategy": disp.split(" ", 1)[-1][:18],
                        "Beta Contrib (%)": m_o["beta_return_contrib_pct"],
                        "Pure Alpha (%)": m_o["alpha_annual_pct"],
                    })
                df_attr = pd.DataFrame(attr_rows)
                fig_attr = go.Figure()
                fig_attr.add_trace(go.Bar(x=df_attr["Strategy"], y=df_attr["Beta Contrib (%)"], name="Market Beta Contrib (%/yr)", marker_color="#38bdf8"))
                fig_attr.add_trace(go.Bar(x=df_attr["Strategy"], y=df_attr["Pure Alpha (%)"], name="Pure Jensen Alpha (%/yr)", marker_color="#10b981"))
                fig_attr.update_layout(
                    barmode="group",
                    title=dict(text="🔍 OOS Beta vs Alpha 收益归因 (%/yr)" if is_zh else "🔍 OOS Beta vs Pure Alpha Attribution (%/yr)", font=dict(color="#ffffff", size=13)),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#94a3b8"),
                    height=370,
                    margin=dict(l=10, r=10, t=40, b=10),
                    legend=dict(orientation="h", yanchor="bottom", y=-0.32, xanchor="center", x=0.5),
                )
                st.plotly_chart(fig_attr, use_container_width=True)
