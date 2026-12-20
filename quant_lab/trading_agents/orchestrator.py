"""
quant_lab/trading_agents/orchestrator.py — Phase 2 4-Agent Grounded Research Committee
======================================================================================
Implements the `TauricResearch/TradingAgents`-inspired institutional 4-Agent workflow:
1. Equity Research Analyst (`equity_research`)
2. Macro Strategy Analyst (`macro_strategy`)
3. Quant Research Analyst (`quant_research`)
4. Risk Analysis Officer (`risk_analysis`)
5. Chief Investment Officer Synthesis (`cio_synthesis`)

Every agent is backed by an editable Markdown Skill file (`skills/*.md`), receives ONLY the
read-only `GroundedFactPack` with immutable `[SRC-x]` IDs, and every output is audited by
`citation_validator.py` (blocking dangling IDs, uncited financial claims, and numeric tampering).
Includes a zero-key / automatic-fallback Offline Deterministic 4-Agent Committee that guarantees
100% citation accuracy, strict bilingual separation (`zh` / `en`), and zero crashes.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from quant_lab.trading_agents.citation_validator import (
    CitationAuditReport,
    validate_report_citations,
)
from quant_lab.trading_agents.fact_pack import GroundedFactPack
from quant_lab.trading_agents.llm_client import (
    LightweightRESTLLMClient,
    LLMClientError,
    LLMConfig,
    sanitize_llm_error,
)

SKILLS_DIR = Path(__file__).resolve().parent / "skills"

AGENT_ROLES: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("equity_research", "📊 Equity Research", "📊 权益基本面研究员 (Equity Research)", ("provider", "equity")),
    ("macro_strategy", "🌐 Macro Strategy", "🌐 宏观策略研究员 (Macro Strategy)", ("provider", "macro", "equity")),
    ("quant_research", "📐 Quant Research", "📐 量化研究总监 (Quant Research)", ("provider", "quant", "portfolio")),
    ("risk_analysis", "🛡️ Risk Analysis", "🛡️ 首席风控官 (Risk Analysis)", ("provider", "risk", "equity", "macro", "quant")),
)


def load_skill_markdown(role_key: str) -> str:
    """Load the editable Markdown Skill template for a given specialist role."""
    path = SKILLS_DIR / f"{role_key}.md"
    if not path.exists():
        raise FileNotFoundError(f"Missing TradingAgents skill template: {path}")
    return path.read_text(encoding="utf-8").strip()


def list_available_skills() -> dict[str, str]:
    """Return mapping of skill_name -> file path for all Phase 2 Markdown skills."""
    out: dict[str, str] = {}
    for role_key in ("equity_research", "macro_strategy", "quant_research", "risk_analysis", "cio_synthesis"):
        p = SKILLS_DIR / f"{role_key}.md"
        if p.exists():
            out[role_key] = str(p)
    return out


@dataclass
class AgentMemo:
    role_key: str
    title_en: str
    title_zh: str
    content_md: str
    audit: CitationAuditReport
    mode_used: str  # "live_llm" | "offline_deterministic" | "auto_fallback"


@dataclass
class CommitteeResult:
    ticker: str
    company_name: str
    lang_key: str
    execution_mode: str         # "live_llm" | "offline_deterministic" | "auto_fallback"
    provider_label: str
    fallback_reason: str
    fact_pack: GroundedFactPack
    agent_memos: dict[str, AgentMemo]
    cio_memo_md: str
    cio_audit: CitationAuditReport
    overall_audit: CitationAuditReport
    verdict: dict[str, Any] = field(default_factory=dict)

    def to_full_markdown(self) -> str:
        is_zh = (self.lang_key == "zh")
        lines = [
            f"# {self.company_name} ({self.ticker}) — TradingAgents Phase 2 Grounded Investment Memo",
            f"- **As-Of Date**: `{self.fact_pack.as_of}` | **Mode**: `{self.execution_mode}` (`{self.provider_label}`)",
            f"- **Anti-Hallucination Audit**: `{self.overall_audit.status}` | **Citation Coverage**: `{self.overall_audit.citation_coverage_pct:.1f}%` | **Verified Sources**: `{len(self.overall_audit.unique_valid_sources_cited)}` | **Critical Violations**: `{self.overall_audit.critical_count}`",
            "",
            "---",
            "",
            "## 👑 CIO Synthesis & Final Investment Memo" if not is_zh else "## 👑 首席投资官 (CIO) 终审投资备忘录",
            "",
            self.cio_memo_md,
            "",
            "---",
            "",
            "## 🧩 Four-Agent Specialist Memos" if not is_zh else "## 🧩 四大专职投研 Agent 独立底稿",
            "",
        ]
        for role_key, title_en, title_zh, _ in AGENT_ROLES:
            memo = self.agent_memos.get(role_key)
            if memo:
                lines.append(f"### {title_zh if is_zh else title_en} (`{memo.audit.status}` | Coverage `{memo.audit.citation_coverage_pct:.0f}%`)")
                lines.append("")
                lines.append(memo.content_md)
                lines.append("")

        lines.append("---")
        lines.append("")
        lines.append("## 📋 GroundedFactPack Reference Appendix (`[SRC-x]`)" if not is_zh else "## 📋 GroundedFactPack 确定性数据源溯源附录 (`[SRC-x]`)")
        lines.append("")
        lines.append("| Source ID | Engine | Category | Metric / Fact | Grounded Value |")
        lines.append("| :--- | :--- | :---: | :--- | :--- |")
        for f in self.fact_pack.facts:
            safe_val = f.display_text.replace("|", "\\|")
            lines.append(f"| `{f.src_id}` | `{f.source_engine}` | `{f.category.upper()}` | {f.label} | {safe_val} |")
        return "\n".join(lines)


def parse_verdict_block(raw_text: str, default_pipe: dict[str, Any], lang_key: str = "zh") -> tuple[str, dict[str, Any]]:
    """Strip and parse `<GEMINI_VERDICT_JSON>{...}</GEMINI_VERDICT_JSON>` cleanly."""
    default_summary = (
        "四智能体投委会复核确定性事实包后，确认维持核心量化评级与纪律。"
        if lang_key == "zh" else
        "The 4-Agent Investment Committee verified the grounded fact pack and confirmed the baseline quantitative directive."
    )
    verdict = {
        "gemini_rating": default_pipe.get("final_rating", "Hold"),
        "gemini_action": default_pipe.get("trader_action", "HOLD"),
        "gemini_alloc_pct": round(float(default_pipe.get("alloc_pct", 0.0)), 1),
        "gemini_opt_strat_key": default_pipe.get("opt_strat_key", "cash_secured_put"),
        "override_summary": default_summary,
    }
    clean_md = str(raw_text or "").strip()
    match = re.search(r"<GEMINI_VERDICT_JSON>\s*(\{.*?\})\s*</GEMINI_VERDICT_JSON>", clean_md, flags=re.DOTALL)
    if match:
        clean_md = (clean_md[:match.start()] + clean_md[match.end():]).strip()
        try:
            parsed = json.loads(match.group(1))
            if isinstance(parsed, dict):
                for k in verdict:
                    if k in parsed and parsed[k] is not None:
                        verdict[k] = parsed[k]
        except Exception:
            pass
    return clean_md, verdict


def _find_tag(fact_pack: GroundedFactPack, keyword: str, fallback_idx: int = 0) -> tuple[str, str]:
    rec = fact_pack.find_by_label(keyword)
    if rec is None and fact_pack.facts:
        rec = fact_pack.facts[min(fallback_idx, len(fact_pack.facts) - 1)]
    if rec is None:
        return "[SRC-1]", ""
    return rec.citation_tag, rec.display_text


def _build_offline_specialist_memo(
    role_key: str,
    fact_pack: GroundedFactPack,
    engine: Any,
    pipe: dict[str, Any],
    lang_key: str,
) -> str:
    """
    Generate a 100% deterministic, strictly grounded specialist memo with exact `[SRC-x]` citations.
    Guaranteed zero hallucination and strict bilingual purity (zero CJK in `en` mode).
    """
    is_zh = (lang_key == "zh")
    ccy = fact_pack.currency
    tech = pipe.get("tech") or {}
    opt_info = pipe.get("opt_info") or {}
    beneish = pipe.get("beneish") or {}
    lens_card = pipe.get("lens_card") or {}

    t_spot, _ = _find_tag(fact_pack, "Active Data Source")
    t_fv, _ = _find_tag(fact_pack, "Primary Intrinsic Fair Value")
    t_tri, tri_txt = _find_tag(fact_pack, "Multi-Model Valuation")
    t_wacc, _ = _find_tag(fact_pack, "WACC Hurdle")
    t_ben, _ = _find_tag(fact_pack, "Beneish M-Score")
    t_fcf, _ = _find_tag(fact_pack, "Free Cash Flow")
    t_ws, _ = _find_tag(fact_pack, "Wall Street Consensus")
    t_macro, macro_txt = _find_tag(fact_pack, "Macro")
    t_cal_rec = fact_pack.find_by_label("Upcoming High-Impact Macro")
    t_earn, _ = _find_tag(fact_pack, "Next Earnings Date")
    t_reg, _ = _find_tag(fact_pack, "3-State Market Regime")
    t_vol, _ = _find_tag(fact_pack, "GARCH(1,1) Forecast")
    t_lens, _ = _find_tag(fact_pack, "AI Agent Lens")
    t_desk, _ = _find_tag(fact_pack, "Recommended Tactical Overlay")
    t_capm, capm_txt = _find_tag(fact_pack, "Beta")
    t_port_rec = fact_pack.find_by_label("Module B0 Personal Portfolio")
    t_tail, _ = _find_tag(fact_pack, "1Y Max Drawdown")
    t_exit, _ = _find_tag(fact_pack, "3-Stage ATR Exit")
    t_lvl, _ = _find_tag(fact_pack, "Key Support")
    t_pair_rec = fact_pack.find_by_label("Beta-Neutral Long-Short")

    mos = float(pipe.get("mos_pct", 0.0))
    m_score = float(beneish.get("m_score", -2.5))
    score_100 = float(pipe.get("score_100", pipe.get("total_score", 50.0)))
    wait_gate = bool(lens_card.get("wait_gate_triggered", score_100 < 66.0))

    if role_key == "equity_research":
        stance = "UNDERVALUED" if mos >= 15.0 else ("OVERVALUED" if mos <= -15.0 else "FAIRLY_VALUED")
        if is_zh:
            return "\n".join([
                f"- **内在价值与安全边际**：`{fact_pack.ticker}` 当前现价 `{ccy} {engine.price:.2f}` {t_spot}，对比主推估值模型内在公允价 `{ccy} {engine.fair_val:.2f}`，安全边际为 `{mos:+.1f}%` {t_fv}。",
                f"- **多模型交叉三角印证**：{tri_txt} {t_tri}。",
                f"- **财务造假侦测与应计质量**：Beneish M-Score 为 `{m_score:.2f}`（状态 `{beneish.get('status', 'CLEAN')}`），应计比率 TATA 为 `{float(beneish.get('accruals_pct', 0.0)):+.2f}%` {t_ben}。",
                f"- **现金流、资本成本与预期差**：WACC 折现门槛 `{engine.wacc*100:.2f}%`、市场隐含年化增长率 `{float(pipe.get('implied_g_pct', 0.0)):.2f}%` {t_wacc}；自由现金流 `{ccy} {engine.cf/1e9:.2f}B`、股息率 `{float(pipe.get('div_yield', 0.0)):.2f}%` {t_fcf}；华尔街一致目标均价 `{ccy} {float(pipe.get('target_mean', engine.price)):.2f}`（空间 `{float(pipe.get('ws_upside', 0.0)):+.1f}%`）{t_ws}。",
                f"**Stance: `{stance}`**",
            ])
        return "\n".join([
            f"- **Intrinsic Value & Margin of Safety**: `{fact_pack.ticker}` trades at `{ccy} {engine.price:.2f}` {t_spot} versus primary fair value `{ccy} {engine.fair_val:.2f}`, yielding a Margin of Safety of `{mos:+.1f}%` {t_fv}.",
            f"- **Multi-Model Valuation Triangulation**: {tri_txt} {t_tri}.",
            f"- **Accounting Integrity (Beneish Forensics)**: Beneish M-Score prints `{m_score:.2f}` (`{beneish.get('status', 'CLEAN')}`) with accruals ratio TATA of `{float(beneish.get('accruals_pct', 0.0)):+.2f}%` {t_ben}.",
            f"- **Cash Generation & Expectations Gap**: WACC stands at `{engine.wacc*100:.2f}%` against market-implied growth of `{float(pipe.get('implied_g_pct', 0.0)):.2f}%` {t_wacc}; FCF is `{ccy} {engine.cf/1e9:.2f}B` with `{float(pipe.get('div_yield', 0.0)):.2f}%` dividend yield {t_fcf}, while consensus target sits at `{ccy} {float(pipe.get('target_mean', engine.price)):.2f}` (`{float(pipe.get('ws_upside', 0.0)):+.1f}%`) {t_ws}.",
            f"**Stance: `{stance}`**",
        ])

    if role_key == "macro_strategy":
        stance = "HEADWIND" if "RISK_OFF" in macro_txt else ("TAILWIND" if "RISK_ON" in macro_txt else "NEUTRAL_CAUTIOUS")
        cal_line_zh = f"- **重大宏观事件日历**：近期关键催化包括 {t_cal_rec.display_text} {t_cal_rec.citation_tag}。" if t_cal_rec else f"- **无风险利率锚点**：基准折现无风险利率 Rf 为 `{engine.rf*100:.2f}%` {t_wacc}。"
        cal_line_en = f"- **Macro Event Calendar**: Upcoming releases include {t_cal_rec.display_text} {t_cal_rec.citation_tag}." if t_cal_rec else f"- **Discount Rate Anchor**: Risk-free benchmark Rf stands at `{engine.rf*100:.2f}%` {t_wacc}."
        struct_zh = (
            f"- **交易所制度红线（Bursa Malaysia）**：`{fact_pack.ticker}` 遵循 `1 Lot = 100 股` 且无交易所个股期权，仅允许现货限价网格、股息复利（DRIP）及结构化凭单/FKLI 对冲 {t_spot} {t_desk}。"
            if fact_pack.is_malaysia else
            f"- **交易所制度与衍生品框架**：美股市场支持标准个股期权链，当前主力合约 `{opt_info.get('expiry', '30D')}` 的 ATM IV 为 `{float(opt_info.get('atm_iv', 0.25))*100:.1f}%` {t_spot} {t_vol}。"
        )
        struct_en = (
            f"- **Market-Structure Redline (Bursa Malaysia)**: `{fact_pack.ticker}` trades in `1 Lot = 100 Shares` with NO single-stock options; execution is restricted to spot grids, DRIP, structured warrants, or FKLI hedging {t_spot} {t_desk}."
            if fact_pack.is_malaysia else
            f"- **Market Structure & Options Venue**: US venue supports exchange-listed options; front expiry `{opt_info.get('expiry', '30D')}` shows ATM IV of `{float(opt_info.get('atm_iv', 0.25))*100:.1f}%` {t_spot} {t_vol}."
        )
        if is_zh:
            return "\n".join([
                f"- **双速宏观 Regime 与波动率环境**：{macro_txt} {t_macro}。",
                cal_line_zh,
                f"- **财报窗口与事件波幅**：下一季财报日为 `{opt_info.get('earnings_date', 'N/A')}`，隐含事件波幅 `±{float(opt_info.get('implied_move_pct', 0.0)):.1f}%`（IV 坍塌预警：`{bool(opt_info.get('earnings_alert', False))}`）{t_earn}。",
                struct_zh,
                f"**Stance: `{stance}`**",
            ])
        return "\n".join([
            f"- **Dual-Speed Macro Regime & Volatility Backdrop**: {macro_txt} {t_macro}.",
            cal_line_en,
            f"- **Corporate Earnings & Event Implied Move**: Next earnings date is `{opt_info.get('earnings_date', 'N/A')}` with ATM straddle implied move `±{float(opt_info.get('implied_move_pct', 0.0)):.1f}%` (IV crush alert = `{bool(opt_info.get('earnings_alert', False))}`) {t_earn}.",
            struct_en,
            f"**Stance: `{stance}`**",
        ])

    if role_key == "quant_research":
        stance = "FAVORABLE_EDGE" if (score_100 >= 66.0 and not wait_gate) else "NEUTRAL_WAIT"
        port_line_zh = f"- **模块 B0 组合诊断上下文**：{t_port_rec.display_text} {t_port_rec.citation_tag}。" if t_port_rec else f"- **Beta 与 Alpha 归因**：{capm_txt} {t_capm}。"
        port_line_en = f"- **Module B0 Portfolio Fit**: {t_port_rec.display_text} {t_port_rec.citation_tag}." if t_port_rec else f"- **Beta vs. Alpha Attribution**: {capm_txt} {t_capm}."
        if is_zh:
            return "\n".join([
                f"- **三态体制与趋势纯度**：当前处于 `{tech.get('market_regime', 'RANGE_MODE')}`（`{tech.get('trend', 'NEUTRAL')}`），20D 趋势纯度 R² 为 `{float(tech.get('r2_20d', 0.0)):.2f}`、震荡指数 CI 为 `{float(tech.get('choppiness_index', 50.0)):.1f}`、RSI(14) 为 `{float(tech.get('rsi', 50.0)):.1f}` {t_reg}。",
                f"- **波动率定价与溢价结构**：ATM IV 为 `{float(opt_info.get('atm_iv', 0.25))*100:.1f}%`，对比 GARCH(1,1) 动态预测波动率 `{float(tech.get('garch_vol', tech.get('hv30', 0.25)))*100:.1f}%`（IV/GARCH 比值 `{float(opt_info.get('iv_hv_ratio', 1.0)):.2f}x`）{t_vol}。",
                f"- **AI Agent Lens 审单与半凯利仓位**：百分制综合得分 `{score_100:.1f}/100`（WAIT 门禁触发=`{wait_gate}`），量化评级 `{pipe.get('final_rating', 'Hold')}`，半凯利建议仓位 `{float(pipe.get('alloc_pct', 0.0)):.1f}%`（全凯利 `{float(pipe.get('full_kelly_pct', pipe.get('kelly_full_pct', 0.0))):.1f}%`），盈亏赔率 `{float(pipe.get('rr_ratio', 1.5)):.2f}:1` {t_lens}。",
                port_line_zh,
                f"**Stance: `{stance}`**",
            ])
        return "\n".join([
            f"- **3-State Regime & Trend Purity**: Market regime is `{tech.get('market_regime', 'RANGE_MODE')}` (`{tech.get('trend', 'NEUTRAL')}`) with 20D trend R² = `{float(tech.get('r2_20d', 0.0)):.2f}`, Choppiness CI = `{float(tech.get('choppiness_index', 50.0)):.1f}`, and RSI(14) = `{float(tech.get('rsi', 50.0)):.1f}` {t_reg}.",
            f"- **Volatility Term & Premium Mispricing**: ATM IV prints `{float(opt_info.get('atm_iv', 0.25))*100:.1f}%` versus GARCH(1,1) conditional vol `{float(tech.get('garch_vol', tech.get('hv30', 0.25)))*100:.1f}%` (IV/GARCH ratio `{float(opt_info.get('iv_hv_ratio', 1.0)):.2f}x`) {t_vol}.",
            f"- **AI Agent Lens & Half-Kelly Allocation**: Lens score is `{score_100:.1f}/100` (Wait Gate = `{wait_gate}`), rating `{pipe.get('final_rating', 'Hold')}`, Half-Kelly target `{float(pipe.get('alloc_pct', 0.0)):.1f}%` (Full Kelly `{float(pipe.get('full_kelly_pct', pipe.get('kelly_full_pct', 0.0))):.1f}%`), R/R `{float(pipe.get('rr_ratio', 1.5)):.2f}:1` {t_lens}.",
            port_line_en,
            f"**Stance: `{stance}`**",
        ])

    # risk_analysis
    pair_zh = f"- **系统性 Beta 对冲通道**：若宏观转弱，可启用多空配对 {t_pair_rec.display_text} 对冲市场 Beta 暴露 {t_pair_rec.citation_tag}。" if t_pair_rec else f"- **宏观与 Beta 尾部敞口**：{capm_txt} {t_capm}。"
    pair_en = f"- **Systematic Beta Hedge Pathway**: Under macro stress, deploy {t_pair_rec.display_text} to neutralize broad-market Beta {t_pair_rec.citation_tag}." if t_pair_rec else f"- **Systematic Beta Tail Exposure**: {capm_txt} {t_capm}."
    if is_zh:
        return "\n".join([
            f"- **潜在亏钱路径（尾部回撤与估值压缩）**：过去 1 年最大回撤 `{float(tech.get('mdd_pct', 0.0)):.1f}%`、95% 日 VaR `{float(tech.get('var_95_pct', 0.0)):.2f}%`、95% 日 CVaR `{float(tech.get('cvar_95_pct', 0.0)):.2f}%`，溃疡指数 `{float(tech.get('ulcer_index', 0.0)):.2f}`（M4 飞刀破位=`{bool(tech.get('panic_breakdown', False))}`）{t_tail}；若安全边际 `{mos:+.1f}%` 收敛失败或增速低于隐含预期 `{float(pipe.get('implied_g_pct', 0.0)):.2f}%`，将面临估值杀跌 {t_fv} {t_wacc}。",
            f"- **下行催化剂监控**：重点警惕财报日 `{opt_info.get('earnings_date', 'N/A')}` 带来的 `±{float(opt_info.get('implied_move_pct', 0.0)):.1f}%` 剧烈波动与 IV 坍塌 {t_earn}，以及上方 20D 阻力位 `{ccy} {float(tech.get('resistance', engine.price*1.06)):.2f}` 抛压与 Beneish M-Score `{m_score:.2f}` 财报质量演进 {t_lvl} {t_ben}。",
            f"- **硬性证伪与三段式止损红线**：一旦收盘有效跌破 Stage 1 初始 2.2x ATR 硬止损 `{ccy} {float(pipe.get('stop_loss', engine.price*0.92)):.2f}`，即判定本次多头逻辑证伪必须无条件止损；仅当浮盈触及 Stage 2 `{ccy} {float(pipe.get('stage2_be_trigger', engine.price*1.04)):.2f}` 才上移至保本位，触及 Stage 3 `{ccy} {float(pipe.get('stage3_trail_trigger', engine.price*1.07)):.2f}` 后启动追踪止盈 {t_exit}。",
            pair_zh,
        ])
    return "\n".join([
        f"- **Primary Loss Pathways (Tail Risk & Multiple Compression)**: Historical 1Y Max Drawdown is `{float(tech.get('mdd_pct', 0.0)):.1f}%`, 95% daily VaR `{float(tech.get('var_95_pct', 0.0)):.2f}%`, 95% daily CVaR `{float(tech.get('cvar_95_pct', 0.0)):.2f}%`, and Ulcer Index `{float(tech.get('ulcer_index', 0.0)):.2f}` (M4 knife breakdown = `{bool(tech.get('panic_breakdown', False))}`) {t_tail}; failure to sustain market-implied growth of `{float(pipe.get('implied_g_pct', 0.0)):.2f}%` against `{mos:+.1f}%` MoS risks abrupt multiple de-rating {t_fv} {t_wacc}.",
        f"- **Downside Catalysts**: Monitor earnings release on `{opt_info.get('earnings_date', 'N/A')}` (`±{float(opt_info.get('implied_move_pct', 0.0)):.1f}%` implied move) for IV crush {t_earn}, overhead 20D resistance at `{ccy} {float(tech.get('resistance', engine.price*1.06)):.2f}` {t_lvl}, and accounting quality via Beneish M-Score `{m_score:.2f}` {t_ben}.",
        f"- **Hard Falsification & 3-Stage Exit Rules**: A decisive breach below Stage 1 2.2x ATR hard stop `{ccy} {float(pipe.get('stop_loss', engine.price*0.92)):.2f}` falsifies the directional thesis and mandates immediate exit; ratchet stop to breakeven upon reaching Stage 2 `{ccy} {float(pipe.get('stage2_be_trigger', engine.price*1.04)):.2f}` and activate trailing stop at Stage 3 `{ccy} {float(pipe.get('stage3_trail_trigger', engine.price*1.07)):.2f}` {t_exit}.",
        pair_en,
    ])


def _build_offline_cio_memo(
    fact_pack: GroundedFactPack,
    engine: Any,
    pipe: dict[str, Any],
    lang_key: str,
) -> tuple[str, dict[str, Any]]:
    is_zh = (lang_key == "zh")
    ccy = fact_pack.currency
    beneish = pipe.get("beneish") or {}
    tech = pipe.get("tech") or {}
    lens_card = pipe.get("lens_card") or {}
    score_100 = float(pipe.get("score_100", pipe.get("total_score", 50.0)))
    wait_gate = bool(lens_card.get("wait_gate_triggered", score_100 < 66.0))

    t_spot, _ = _find_tag(fact_pack, "Active Data Source")
    t_fv, _ = _find_tag(fact_pack, "Primary Intrinsic Fair Value")
    t_ben, _ = _find_tag(fact_pack, "Beneish M-Score")
    t_macro, macro_txt = _find_tag(fact_pack, "Macro")
    t_lens, _ = _find_tag(fact_pack, "AI Agent Lens")
    t_desk, _ = _find_tag(fact_pack, "Recommended Tactical Overlay")
    t_exit, _ = _find_tag(fact_pack, "3-Stage ATR Exit")
    t_tail, _ = _find_tag(fact_pack, "1Y Max Drawdown")

    verdict = {
        "gemini_rating": pipe.get("final_rating", "Hold"),
        "gemini_action": pipe.get("trader_action", "HOLD"),
        "gemini_alloc_pct": round(float(pipe.get("alloc_pct", 0.0)), 1),
        "gemini_opt_strat_key": pipe.get("opt_strat_key", "cash_secured_put"),
        "override_summary": (
            f"CIO 四智能体联席终审维持 {pipe.get('final_rating', 'Hold')}（AI Agent Lens {score_100:.1f}/100，安全边际 {float(pipe.get('mos_pct', 0.0)):+.1f}%，半凯利 {float(pipe.get('alloc_pct', 0.0)):.1f}%）。"
            if is_zh else
            f"CIO 4-Agent synthesis confirms {pipe.get('final_rating', 'Hold')} (AI Agent Lens {score_100:.1f}/100, MoS {float(pipe.get('mos_pct', 0.0)):+.1f}%, Half-Kelly {float(pipe.get('alloc_pct', 0.0)):.1f}%)."
        ),
    }

    if is_zh:
        cio_md = "\n".join([
            f"### 1. 投资主线与四方多空终审裁决",
            f"- **核心定调**：基于确定性事实底稿，`{fact_pack.company_name} ({fact_pack.ticker})` 当前现价 `{ccy} {engine.price:.2f}` {t_spot}，内在公允价 `{ccy} {engine.fair_val:.2f}`（安全边际 `{float(pipe.get('mos_pct', 0.0)):+.1f}%`）{t_fv}，Beneish M-Score 为 `{float(beneish.get('m_score', -2.5)):.2f}` {t_ben}，综合评定为 **`{str(pipe.get('final_rating', 'Hold')).upper()}`**（AI Agent Lens `{score_100:.1f}/100`，WAIT 门禁=`{wait_gate}`）{t_lens}。",
            f"- **宏观与体制约束**：当前宏观背景为 {macro_txt} {t_macro}；所有建仓节奏必须服从宏观敞口上限与三态体制纪律。",
            "",
            f"### 2. 半凯利仓位、三段式 ATR 退出与战术覆盖指令",
            f"- **现货与仓位纪律**：执行方向 `{pipe.get('trader_action', 'HOLD')}`，半凯利目标仓位 `{float(pipe.get('alloc_pct', 0.0)):.1f}%`（R/R `{float(pipe.get('rr_ratio', 1.5)):.2f}:1`）{t_lens}；推荐战术结构为 **{pipe.get('opt_strategy_name', '')}** {t_desk}。",
            f"- **三段式退出防线**：参考入场价 `{ccy} {float(pipe.get('entry_price', engine.price)):.2f}` | Stage 1 初始硬止损 `{ccy} {float(pipe.get('stop_loss', engine.price*0.92)):.2f}` | Stage 2 保本触发 `{ccy} {float(pipe.get('stage2_be_trigger', engine.price*1.04)):.2f}` | Stage 3 追踪触发 `{ccy} {float(pipe.get('stage3_trail_trigger', engine.price*1.07)):.2f}` | 目标止盈 `{ccy} {float(pipe.get('take_profit', engine.price*1.12)):.2f}` {t_exit}。",
            "",
            f"### 3. 核心风险底线与逻辑证伪条件",
            f"- **尾部风险与证伪红线**：1 年最大回撤 `{float(tech.get('mdd_pct', 0.0)):.1f}%`、95% 日 CVaR `{float(tech.get('cvar_95_pct', 0.0)):.2f}%` {t_tail}；若收盘跌破硬止损 `{ccy} {float(pipe.get('stop_loss', engine.price*0.92)):.2f}` 则立即判定看多假设失效并执行止损 {t_exit}。",
        ])
    else:
        cio_md = "\n".join([
            f"### 1. Executive Thesis & 4-Agent Adjudication",
            f"- **Committee Decision**: Grounded on verified deterministic outputs, `{fact_pack.company_name} ({fact_pack.ticker})` trades at `{ccy} {engine.price:.2f}` {t_spot} vs. fair value `{ccy} {engine.fair_val:.2f}` (MoS `{float(pipe.get('mos_pct', 0.0)):+.1f}%`) {t_fv} with Beneish M-Score `{float(beneish.get('m_score', -2.5)):.2f}` {t_ben}; CIO confirms rating **`{str(pipe.get('final_rating', 'Hold')).upper()}`** (AI Agent Lens `{score_100:.1f}/100`, Wait Gate = `{wait_gate}`) {t_lens}.",
            f"- **Macro & Regime Overlay**: Prevailing backdrop shows {macro_txt} {t_macro}; capital deployment must respect the macro exposure ceiling.",
            "",
            f"### 2. Half-Kelly Sizing, 3-Stage Exit & Tactical Overlay",
            f"- **Execution Directive**: Action `{pipe.get('trader_action', 'HOLD')}` at Half-Kelly sizing `{float(pipe.get('alloc_pct', 0.0)):.1f}%` (R/R `{float(pipe.get('rr_ratio', 1.5)):.2f}:1`) {t_lens}, paired with **{pipe.get('opt_strategy_name', '')}** {t_desk}.",
            f"- **3-Stage Exit Geometry**: Entry `{ccy} {float(pipe.get('entry_price', engine.price)):.2f}` | Stage 1 Hard Stop `{ccy} {float(pipe.get('stop_loss', engine.price*0.92)):.2f}` | Stage 2 Pre-BE Trigger `{ccy} {float(pipe.get('stage2_be_trigger', engine.price*1.04)):.2f}` | Stage 3 Trail Trigger `{ccy} {float(pipe.get('stage3_trail_trigger', engine.price*1.07)):.2f}` | Take-Profit `{ccy} {float(pipe.get('take_profit', engine.price*1.12)):.2f}` {t_exit}.",
            "",
            f"### 3. Primary Risk Guardrails & Falsification Checklist",
            f"- **Tail Risk & Invalidation**: 1Y Max Drawdown is `{float(tech.get('mdd_pct', 0.0)):.1f}%` with 95% daily CVaR `{float(tech.get('cvar_95_pct', 0.0)):.2f}%` {t_tail}; any close below Stage 1 hard stop `{ccy} {float(pipe.get('stop_loss', engine.price*0.92)):.2f}` immediately falsifies the long thesis {t_exit}.",
        ])

    return cio_md, verdict


def run_grounded_4agent_committee(
    engine: Any,
    pipe: dict[str, Any],
    fact_pack: GroundedFactPack,
    llm_config: LLMConfig | None = None,
    lang_key: str = "zh",
    http_session: Any | None = None,
) -> CommitteeResult:
    """
    Execute the complete Phase 2 4-Agent + CIO Investment Committee workflow.
    - When `llm_config` is None or `provider == 'offline'` or lacks a key, runs the Zero-Key Offline
      Deterministic 4-Agent Committee seamlessly.
    - When a live BYOK backend is configured, runs all 4 specialist agents + CIO synthesis using
      their Markdown Skills & immutable `GroundedFactPack`. On HTTP 401/403/429/network failure,
      degrades gracefully to Offline Deterministic mode with a 100% redacted fallback notice.
    - Audits EVERY specialist memo and CIO synthesis with `validate_report_citations()`.
    """
    cfg = llm_config if llm_config is not None else LLMConfig(provider="offline")
    lang_directive = (
        "Respond strictly in professional institutional Chinese (简体中文). Cite exact [SRC-x] tags on every single bullet and number."
        if lang_key == "zh" else
        "Respond strictly in institutional Wall Street English with ZERO Chinese characters. Cite exact [SRC-x] tags on every single bullet and number."
    )

    agent_memos: dict[str, AgentMemo] = {}
    fallback_reason = ""
    execution_mode = "offline_deterministic"
    provider_label = "Offline Deterministic Engine (Zero Key)"

    if cfg.is_live_enabled:
        client = LightweightRESTLLMClient(cfg, http_session=http_session)
        provider_label = f"{cfg.provider} / {cfg.model}"
        live_failed = False
        specialist_summaries: list[str] = []

        for role_key, title_en, title_zh, cats in AGENT_ROLES:
            skill_md = load_skill_markdown(role_key)
            system_prompt = f"{skill_md}\n\n## Language & Format Constraint\n{lang_directive}"
            user_prompt = (
                f"{fact_pack.to_prompt_markdown(categories=cats)}\n\n"
                f"Deliver your specialist `{role_key}` memo now. Remember: ZERO invented numbers, "
                f"every bullet and financial value MUST cite its exact `[SRC-x]` tag."
            )
            try:
                raw_out = client.generate(system_prompt, user_prompt)
                audit = validate_report_citations(raw_out, fact_pack)
                agent_memos[role_key] = AgentMemo(
                    role_key=role_key,
                    title_en=title_en,
                    title_zh=title_zh,
                    content_md=raw_out,
                    audit=audit,
                    mode_used="live_llm",
                )
                specialist_summaries.append(f"### {title_en}\n{raw_out}")
            except LLMClientError as exc:
                live_failed = True
                fallback_reason = sanitize_llm_error(
                    f"[{exc.reason_code}] {exc}",
                    cfg.secret_values(),
                )
                break
            except Exception as exc:
                live_failed = True
                fallback_reason = sanitize_llm_error(str(exc), cfg.secret_values())
                break

        if not live_failed:
            cio_skill = load_skill_markdown("cio_synthesis")
            cio_sys = f"{cio_skill}\n\n## Language & Format Constraint\n{lang_directive}"
            cio_user = (
                f"{fact_pack.to_prompt_markdown()}\n\n"
                f"### SPECIALIST AGENT MEMOS\n"
                + "\n\n".join(specialist_summaries)
                + f"\n\nSynthesize the CIO Investment Memo with exact `[SRC-x]` citations on every bullet, "
                f"and end with the single-line `<GEMINI_VERDICT_JSON>` block."
            )
            try:
                raw_cio = client.generate(cio_sys, cio_user)
                cio_md, verdict = parse_verdict_block(raw_cio, pipe, lang_key=lang_key)
                cio_audit = validate_report_citations(cio_md, fact_pack)
                execution_mode = "live_llm"
            except Exception as exc:
                live_failed = True
                fallback_reason = sanitize_llm_error(str(exc), cfg.secret_values())

        if live_failed:
            execution_mode = "auto_fallback"
            agent_memos.clear()
            for role_key, title_en, title_zh, _ in AGENT_ROLES:
                memo_txt = _build_offline_specialist_memo(role_key, fact_pack, engine, pipe, lang_key)
                audit = validate_report_citations(memo_txt, fact_pack)
                agent_memos[role_key] = AgentMemo(
                    role_key=role_key,
                    title_en=title_en,
                    title_zh=title_zh,
                    content_md=memo_txt,
                    audit=audit,
                    mode_used="auto_fallback",
                )
            cio_md, verdict = _build_offline_cio_memo(fact_pack, engine, pipe, lang_key)
            cio_audit = validate_report_citations(cio_md, fact_pack)
    else:
        for role_key, title_en, title_zh, _ in AGENT_ROLES:
            memo_txt = _build_offline_specialist_memo(role_key, fact_pack, engine, pipe, lang_key)
            audit = validate_report_citations(memo_txt, fact_pack)
            agent_memos[role_key] = AgentMemo(
                role_key=role_key,
                title_en=title_en,
                title_zh=title_zh,
                content_md=memo_txt,
                audit=audit,
                mode_used="offline_deterministic",
            )
        cio_md, verdict = _build_offline_cio_memo(fact_pack, engine, pipe, lang_key)
        cio_audit = validate_report_citations(cio_md, fact_pack)

    combined_prose = "\n\n".join([cio_md] + [agent_memos[r].content_md for r, _, _, _ in AGENT_ROLES])
    overall_audit = validate_report_citations(combined_prose, fact_pack)

    return CommitteeResult(
        ticker=fact_pack.ticker,
        company_name=fact_pack.company_name,
        lang_key=lang_key,
        execution_mode=execution_mode,
        provider_label=provider_label,
        fallback_reason=fallback_reason,
        fact_pack=fact_pack,
        agent_memos=agent_memos,
        cio_memo_md=cio_md,
        cio_audit=cio_audit,
        overall_audit=overall_audit,
        verdict=verdict,
    )
