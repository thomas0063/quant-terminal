"""
quant_lab/trading_agents/ui_panel.py — Phase 2 In-Place Tab 8 Stage 6 Upgrade UI
================================================================================
Mounted directly inside existing Tab [8] (NO duplicate TradingAgents Tab!).
Upgrades legacy Stage 6 into the full Phase 2 `TradingAgents` 4-Agent Anti-Hallucination
Grounded Research Brain:
- 4 Specialist Agents (Equity Research / Macro Strategy / Quant Research / Risk Analysis) + CIO Synthesis
- Immutable `GroundedFactPack` `[SRC-x]` binding (DCF, 3-Stmt DCF, Peer P/E, Beneish, Phase 1 Macro
  Regime & Calendar, CAPM Beta/Alpha, Module B0 Portfolio Diagnostics, DataProvider provenance)
- Automated Citation Validator Banner (`PASSED` / `WARNING` / `BLOCKED` with violation breakdown)
- Multi-backend session-only BYOK (`Offline Deterministic` / `Gemini` / `OpenAI / DeepSeek / OpenRouter`
  / `Ollama`) with ZERO disk writes, ZERO global cache leakage, and one-click Wipe LLM Credentials
- Preserves Tab 8 bidirectional Closed-Loop Verdict Hub & Option Payoff Override Simulation.
"""

from __future__ import annotations

import datetime
from typing import Any, Callable

import pandas as pd
import streamlit as st

from quant_lab.data_provider import get_data_provider
from quant_lab.macro_regime import (
    compute_macro_regime_snapshot,
    get_upcoming_macro_events,
    load_risk_config,
)
from quant_lab.trading_agents.fact_pack import build_grounded_fact_pack
from quant_lab.trading_agents.llm_client import (
    DEFAULT_PROVIDER_PRESETS,
    LLMConfig,
    load_llm_session_config,
    save_llm_session_config,
    wipe_llm_session_credentials,
)
from quant_lab.trading_agents.orchestrator import (
    AGENT_ROLES,
    CommitteeResult,
    list_available_skills,
    run_grounded_4agent_committee,
)


def _fetch_optional_macro_snapshot() -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Read macro regime from existing DataProvider cache (zero heavy work if unavailable)."""
    events = get_upcoming_macro_events(limit=4)
    try:
        provider = get_data_provider()
        today_str = datetime.date.today().isoformat()
        start_str = (datetime.date.today() - datetime.timedelta(days=420)).isoformat()
        spy_df = provider.get_macro_index("SPY", start=start_str, end=today_str)
        vix_df = provider.get_macro_index("^VIX", start=start_str, end=today_str)
        if not spy_df.empty and "Close" in spy_df.columns:
            snap = compute_macro_regime_snapshot(
                spy_df["Close"],
                vix_df["Close"] if (not vix_df.empty and "Close" in vix_df.columns) else None,
                risk_cfg=load_risk_config(),
            )
            return snap, events
    except Exception:
        pass
    return None, events


def render_phase2_grounded_committee_panel(
    engine: Any,
    pipe: dict[str, Any],
    user_cash: float,
    user_shares: int,
    lang_key: str = "zh",
    draw_payoff_fn: Callable[..., Any] | None = None,
) -> None:
    """
    Render the Phase 2 4-Agent Anti-Hallucination Grounded Research Committee in-place inside Tab 8 Stage 6.
    """
    is_zh = (lang_key == "zh")
    st.markdown(
        "#### 🧠 第六阶段：Phase 2 `TradingAgents` 4-Agent 防幻觉引用溯源投研大脑 (Anti-Hallucination Grounded IC)"
        if is_zh else
        "#### 🧠 Stage 6: Phase 2 `TradingAgents` 4-Agent Anti-Hallucination Grounded Research Committee"
    )

    with st.container(border=True):
        st.caption(
            "🛡️ **零 LLM 手算 + 强制 `[SRC-x]` 溯源 + 会话级 BYOK 安全隔离**：4 位专职研究员（`Equity Research` / `Macro Strategy` / `Quant Research` / `Risk Analysis`）与 `CIO` 严格锚定下方确定性事实包，所有输出必经确定性引用校验器拦截悬空来源与数字篡改。**无 API Key 亦可零门槛一键运行离线确定性 4-Agent 备忘录！**"
            if is_zh else
            "🛡️ **Zero LLM Arithmetic + Mandatory `[SRC-x]` Citations + Session-Isolated BYOK**: 4 specialists (`Equity Research`, `Macro Strategy`, `Quant Research`, `Risk Analysis`) + `CIO` reason strictly over an immutable `GroundedFactPack`. Every memo is audited by the Citation Validator to block dangling IDs or tampered figures. **Works out-of-the-box in Zero-Key Offline Mode!**"
        )

        saved_cfg = load_llm_session_config(st.session_state)

        provider_labels = {
            "offline": "🆓 零配置离线确定性 4-Agent 模式（无需 API Key，默认推荐）" if is_zh else "🆓 Zero-Key Offline Deterministic 4-Agent Mode (Default)",
            "gemini": "✨ Google Gemini API (免费额度 BYOK — 纯 REST 直连)" if is_zh else "✨ Google Gemini API (Free Tier BYOK — Direct REST)",
            "openai_compatible": "🔌 OpenAI / DeepSeek / OpenRouter 兼容接口 (BYOK)" if is_zh else "🔌 OpenAI / DeepSeek / OpenRouter Compatible (BYOK)",
            "ollama": "💻 本地 Ollama 推理服务 (免 Key 本地运行)" if is_zh else "💻 Local Ollama Server (No Key Required)",
        }
        provider_keys = list(provider_labels.keys())
        default_idx = provider_keys.index(saved_cfg.provider) if saved_cfg.provider in provider_keys else 0

        c_p1, c_p2, c_p3 = st.columns([1.45, 1.05, 0.85])
        chosen_provider = c_p1.selectbox(
            "🤖 选择投研推理引擎 (LLM Backend)" if is_zh else "🤖 Research Inference Backend",
            options=provider_keys,
            format_func=lambda k: provider_labels[k],
            index=default_idx,
            key="p2_llm_provider_sel",
        )

        preset = DEFAULT_PROVIDER_PRESETS[chosen_provider]
        model_default = saved_cfg.model if saved_cfg.provider == chosen_provider else preset["model"]
        url_default = saved_cfg.base_url if saved_cfg.provider == chosen_provider else preset["base_url"]

        api_key_in = ""
        base_url_in = url_default
        model_in = model_default

        if chosen_provider == "gemini":
            gem_models = ["gemini-2.5-flash", "gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-2.5-pro"]
            m_idx = gem_models.index(model_default) if model_default in gem_models else 0
            model_in = c_p2.selectbox("Gemini 模型" if is_zh else "Gemini Model", options=gem_models, index=m_idx, key="p2_gem_model")
            api_key_in = st.text_input(
                "🔑 Google Gemini API Key（仅驻留浏览器内存 `st.session_state`，绝不落盘）" if is_zh else "🔑 Google Gemini API Key (RAM-Only `st.session_state`, Zero Disk Write)",
                value=saved_cfg.api_key if saved_cfg.provider == "gemini" else "",
                type="password",
                placeholder="AIzaSy...",
                key="p2_gem_key_in",
            )
        elif chosen_provider == "openai_compatible":
            model_in = c_p2.text_input("模型名称 (Model)" if is_zh else "Model Name", value=model_default, key="p2_oai_model")
            k_c1, k_c2 = st.columns([1.15, 1.0])
            api_key_in = k_c1.text_input(
                "🔑 OpenAI / DeepSeek / OpenRouter API Key（仅存内存，绝不落盘）" if is_zh else "🔑 API Key (RAM-Only `st.session_state`, Zero Disk Write)",
                value=saved_cfg.api_key if saved_cfg.provider == "openai_compatible" else "",
                type="password",
                placeholder="sk-...",
                key="p2_oai_key_in",
            )
            base_url_in = k_c2.text_input(
                "REST Base URL",
                value=url_default,
                placeholder="https://api.deepseek.com/v1",
                key="p2_oai_url_in",
            )
        elif chosen_provider == "ollama":
            model_in = c_p2.text_input("Ollama 模型名" if is_zh else "Ollama Model", value=model_default, key="p2_ol_model")
            base_url_in = st.text_input("Ollama Base URL", value=url_default, key="p2_ol_url_in")
        else:
            c_p2.text_input(
                "当前模式 (Active Mode)" if is_zh else "Active Mode",
                value="100% Deterministic Grounded" if not is_zh else "100% 确定性零幻觉模式",
                disabled=True,
                key="p2_off_mode_disp",
            )

        with c_p3:
            st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
            if st.button(
                "🗑️ 清除 LLM 密钥" if is_zh else "🗑️ Wipe LLM Key",
                key="p2_btn_wipe_llm",
                use_container_width=True,
            ):
                wipe_llm_session_credentials(st.session_state)
                st.info("✅ 已彻底销毁当前会话内存中的 LLM 密钥。" if is_zh else "✅ All session LLM credentials wiped from RAM.")

        run_btn = st.button(
            "🏛️ 启动 4-Agent 防幻觉投研委员会并执行引用审计 (Run 4-Agent Grounded IC)"
            if is_zh else
            "🏛️ Run 4-Agent Grounded Investment Committee & Citation Audit",
            key="p2_btn_run_ic",
            use_container_width=True,
        )

        # Build immutable deterministic GroundedFactPack
        provider = get_data_provider()
        macro_snap, macro_events = _fetch_optional_macro_snapshot()
        b0_diag = st.session_state.get("last_b0_portfolio_diag")

        fact_pack = build_grounded_fact_pack(
            engine=engine,
            pipe=pipe,
            user_cash=float(user_cash),
            user_shares=float(user_shares),
            macro_snapshot=macro_snap,
            macro_events=macro_events,
            portfolio_diag=b0_diag if isinstance(b0_diag, dict) else None,
            data_provider=provider,
        )

        result_key = f"p2_ic_res_{engine.ticker}_{chosen_provider}_{model_in}_{user_shares}_{lang_key}"

        if run_btn:
            cfg_run = LLMConfig(
                provider=chosen_provider,
                api_key=api_key_in,
                base_url=base_url_in,
                model=model_in,
            )
            save_llm_session_config(cfg_run, st.session_state)
            with st.spinner(
                "正在依次调度 Equity / Macro / Quant / Risk 四位研究员与 CIO 终审，并执行防幻觉引用校验..."
                if is_zh else
                "Running Equity / Macro / Quant / Risk specialists + CIO Synthesis & Anti-Hallucination Citation Validator..."
            ):
                res = run_grounded_4agent_committee(
                    engine=engine,
                    pipe=pipe,
                    fact_pack=fact_pack,
                    llm_config=cfg_run,
                    lang_key=lang_key,
                )
                st.session_state[result_key] = res

        # Auto-display zero-key deterministic preview if user clicks or already ran
        res_obj: CommitteeResult | None = st.session_state.get(result_key)
        if res_obj is not None:
            st.markdown("---")
            if res_obj.execution_mode == "auto_fallback" and res_obj.fallback_reason:
                st.warning(
                    f"⚡ **云端 LLM 调用异常已自动无感降级至离线确定性 4-Agent 模式（密钥已 100% 脱敏）**：`{res_obj.fallback_reason}`"
                    if is_zh else
                    f"⚡ **Live LLM unavailable — automatically degraded to Offline Deterministic 4-Agent Mode (credentials redacted)**: `{res_obj.fallback_reason}`"
                )

            # 1. Anti-Hallucination Citation Audit Banner
            oa = res_obj.overall_audit
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                "🛡️ 防幻觉引用校验 (Citation Audit)" if is_zh else "🛡️ Citation Audit",
                f"{'✅ ' if oa.status == 'PASSED' else ('⚠️ ' if oa.status == 'WARNING' else '🛑 ')}{oa.status}",
                f"Mode: {res_obj.execution_mode}",
                delta_color="normal" if oa.passed else "inverse",
            )
            m2.metric(
                "📊 结论引用覆盖率 (Coverage)" if is_zh else "📊 Citation Coverage",
                f"{oa.citation_coverage_pct:.1f}%",
                f"{oa.cited_claim_lines}/{oa.total_claim_lines} claims",
                delta_color="off",
            )
            m3.metric(
                "🔗 已溯源有效数据源" if is_zh else "🔗 Verified Sources Cited",
                f"{len(oa.unique_valid_sources_cited)} / {len(res_obj.fact_pack.facts)}",
                f"DataProvider: {res_obj.fact_pack.provider_mode}",
                delta_color="off",
            )
            m4.metric(
                "🚨 拦截悬空/篡改违规" if is_zh else "🚨 Critical Hallucinations",
                f"{oa.critical_count}",
                f"Dangling: {len(oa.dangling_ids)} | Tampered: {len(oa.numeric_mismatches)}",
                delta_color="normal" if oa.critical_count == 0 else "inverse",
            )

            if oa.status == "BLOCKED":
                st.error(
                    f"🛑 **【防幻觉拦截器已触发 (HALLUCINATION BLOCKED)】**：检测到 `{oa.critical_count}` 处严重引用违规（悬空来源 `{oa.dangling_ids}`，数值篡改 `{len(oa.numeric_mismatches)}` 处），严禁作为机构决策直接放行！请查看下方违规明细："
                    if is_zh else
                    f"🛑 **[ANTI-HALLUCINATION INTERCEPT TRIGGERED]**: Detected `{oa.critical_count}` critical violations (dangling IDs `{oa.dangling_ids}`, numeric mismatches `{len(oa.numeric_mismatches)}`). Unverified text is flagged below:"
                )
            elif oa.status == "WARNING":
                st.warning(
                    f"⚠️ **【引用覆盖率警告】**：未发现数值篡改或悬空来源，但存在 `{len(oa.uncited_lines)}` 条无 `[SRC-x]` 标注的裸结论。"
                    if is_zh else
                    f"⚠️ **[Citation Coverage Warning]**: Zero numeric tampering, but `{len(oa.uncited_lines)}` qualitative lines lack `[SRC-x]` anchors."
                )

            if oa.violations:
                v_df = pd.DataFrame([
                    {
                        "Severity": v.severity,
                        "Code": v.code,
                        "Line": v.line_no,
                        "Offending Token": v.offending_token,
                        "Detail": v.detail,
                    }
                    for v in oa.violations
                ])
                st.dataframe(v_df, use_container_width=True, hide_index=True)

            # 2. Bidirectional Closed-Loop Verdict Hub (backward-compatible with legacy Tab 8)
            verdict = res_obj.verdict
            is_overridden = (
                str(verdict.get("gemini_rating", "")).lower() != str(pipe.get("final_rating", "")).lower()
                or str(verdict.get("gemini_opt_strat_key", "")).lower() != str(pipe.get("opt_strat_key", "")).lower()
            )
            badge_bg = "linear-gradient(135deg,#f59e0b,#d97706)" if is_overridden else "linear-gradient(135deg,#10b981,#059669)"
            status_txt = (
                ("⚡ 4-AGENT 投委会已修正初判 (OVERRIDDEN)" if is_overridden else "✅ 4-AGENT 投委会确认初判 (CONFIRMED)")
                if is_zh else
                ("⚡ 4-AGENT IC OVERRIDDEN" if is_overridden else "✅ 4-AGENT IC CONFIRMED")
            )
            st.markdown(
                f"""
                <div style="background:linear-gradient(135deg,rgba(15,23,42,0.95),rgba(30,41,59,0.9));border:1.5px solid #38bdf8;border-radius:12px;padding:16px;margin:12px 0;">
                    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;margin-bottom:8px;">
                        <div style="color:#38bdf8;font-weight:800;font-size:15.5px;">
                            🔄 {'Phase 2 4-Agent 双向闭环裁决中心' if is_zh else 'Phase 2 4-Agent Grounded Arbitration Hub'} ({res_obj.provider_label})
                        </div>
                        <span style="background:{badge_bg};color:#fff;padding:4px 12px;border-radius:999px;font-size:12px;font-weight:800;">{status_txt}</span>
                    </div>
                    <div style="font-size:13.5px;color:#e2e8f0;line-height:1.6;">
                        <b>{'最终评级' if is_zh else 'Final Rating'}:</b> {str(verdict.get('gemini_rating', 'Hold')).upper()} ({verdict.get('gemini_action', 'HOLD')} | {'仓位' if is_zh else 'Alloc'} {verdict.get('gemini_alloc_pct', 0)}%) &nbsp;|&nbsp;
                        <b>{'衍生品/网格结构' if is_zh else 'Tactical Structure'}:</b> {str(verdict.get('gemini_opt_strat_key', '')).upper().replace('_', ' ')}<br>
                        <span style="color:#cbd5e1;">💬 {verdict.get('override_summary', '')}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Optional Payoff override chart when CIO switches options structure
            valid_strat_keys = {"cash_secured_put", "bull_call_spread", "covered_call", "iron_condor", "collar", "bear_put_spread", "protective_put", "straddle"}
            override_k = str(verdict.get("gemini_opt_strat_key") or "").strip().lower()
            if draw_payoff_fn is not None and override_k in valid_strat_keys and override_k != pipe.get("opt_strat_key"):
                opt_info = pipe.get("opt_info") or {}
                fig_ov, ov_mp, ov_ml, ov_stats = draw_payoff_fn(
                    engine, override_k, opt_info.get("T_years", 30 / 365.0), opt_info.get("atm_iv", 0.30), lang_key, pipe.get("opt_legs_meta"), return_stats=True
                )
                st.plotly_chart(fig_ov, use_container_width=True)

            # 3. 5-View Grounded Research Memo Tabs (CIO + 4 Specialists)
            memo_tabs = st.tabs([
                "👑 CIO 终审备忘录" if is_zh else "👑 CIO Synthesis",
                "📊 Equity Research",
                "🌐 Macro Strategy",
                "📐 Quant Research",
                "🛡️ Risk Analysis",
            ])
            with memo_tabs[0]:
                st.markdown(res_obj.cio_memo_md)
            for idx, (rk, _, _, _) in enumerate(AGENT_ROLES, start=1):
                with memo_tabs[idx]:
                    m_obj = res_obj.agent_memos.get(rk)
                    if m_obj:
                        st.caption(
                            f"Audit: `{m_obj.audit.status}` | Citation Coverage: `{m_obj.audit.citation_coverage_pct:.1f}%` | Sources: `{', '.join(m_obj.audit.unique_valid_sources_cited)}`"
                        )
                        st.markdown(m_obj.content_md)

            # 4. Downloadable Institutional Report with Embedded [SRC-x] Appendix
            full_md = res_obj.to_full_markdown()
            st.download_button(
                label="📥 一键下载完整【Phase 2 4-Agent 溯源投资备忘录 + SRC 附录】(.md)" if is_zh else "📥 Download Phase 2 4-Agent Grounded Investment Memo (.md)",
                data=full_md.encode("utf-8"),
                file_name=f"{engine.ticker}_Phase2_4Agent_Grounded_Memo_{datetime.datetime.now().strftime('%Y%m%d')}.md",
                mime="text/markdown",
                use_container_width=True,
                key="p2_btn_download_md",
            )

        # 5. Always inspectable GroundedFactPack & Markdown Skills Audit Expander
        with st.expander(
            f"📋 查看本次确定性事实底稿 `GroundedFactPack` ({len(fact_pack.facts)} 条 `[SRC-x]` 锁定来源) & Markdown Skills"
            if is_zh else
            f"📋 Inspect Immutable `GroundedFactPack` ({len(fact_pack.facts)} `[SRC-x]` Records) & Markdown Skills",
            expanded=False,
        ):
            st.dataframe(pd.DataFrame(fact_pack.to_table_rows()), use_container_width=True, hide_index=True)
            skills_map = list_available_skills()
            st.caption(
                f"📜 Active Markdown Skills ({len(skills_map)}): " + ", ".join(f"`{k}.md`" for k in skills_map.keys())
            )
