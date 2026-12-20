"""
quant_lab/trading_agents/fact_pack.py — Phase 2 Deterministic Grounded Fact Pack
================================================================================
Strict Zero-LLM-Arithmetic Architecture:
- Collects 100% deterministic numerical outputs from:
  1. Existing Valuation & Forensics Engine (`engine`: DCF, 3-Stmt DCF, DDM, Peer P/E, LBO, WACC, Beta/Alpha, CCC)
  2. TradingAgents Quant Pipeline (`pipe`: Beneish M-Score, Market Regime R², GARCH(1,1), ATR 3-Stage Exit, Half-Kelly,
     AI Agent Lens 0-100, Derivatives/Bursa Grid, Pairs Trading, Live Headlines)
  3. Phase 1 Macro Regime & Calendar (`macro_regime.py`: Combined Regime, VIX, 26W SPY trend, FOMC/CPI/NFP)
  4. Phase 1 Beta vs. Alpha Attribution (if supplied)
  5. Module B0 Personal Portfolio Optimizer Diagnostics (if supplied)
  6. Module D1 DataProvider Provenance (`Public yfinance` vs. `Moomoo BYOK`)
- Assigns a globally unique, immutable citation ID (`SRC-1`, `SRC-2`, ...) to every fact record.
- LLM agents may ONLY interpret, debate, and cite these immutable facts; they are forbidden from inventing numbers.
"""

from __future__ import annotations

import datetime
import math
from dataclasses import dataclass
from typing import Any


def _safe_float(val: Any) -> float | None:
    try:
        if val is None or isinstance(val, bool):
            return None
        f = float(val)
        return f if math.isfinite(f) else None
    except Exception:
        return None


def _expand_allowed_numbers(values: list[float | None], is_ratio_pct: bool = False) -> tuple[float, ...]:
    """Expand canonical numeric representations (signed/abs, ratio vs pct) for strict citation auditing."""
    out: list[float] = []
    for v in values:
        fv = _safe_float(v)
        if fv is None:
            continue
        out.append(fv)
        if fv < 0:
            out.append(abs(fv))
        if is_ratio_pct and abs(fv) <= 5.0:
            out.append(fv * 100.0)
            if fv < 0:
                out.append(abs(fv) * 100.0)
    # Deduplicate while preserving order
    uniq: list[float] = []
    for x in out:
        if not any(abs(x - y) < 1e-9 for y in uniq):
            uniq.append(x)
    return tuple(uniq)


@dataclass(frozen=True)
class FactRecord:
    """Single immutable grounded fact bound to a deterministic Python computation engine."""

    src_id: str
    category: str          # "equity" | "macro" | "quant" | "risk" | "portfolio" | "provider"
    source_engine: str     # e.g., "DCF_Engine", "Beneish_Forensics", "Macro_Regime", "DataProvider"
    label: str
    display_text: str
    unit: str = ""
    numeric_value: float | None = None
    allowed_numbers: tuple[float, ...] = ()
    as_of: str = ""

    @property
    def citation_tag(self) -> str:
        return f"[{self.src_id}]"

    @property
    def full_citation_tag(self) -> str:
        return f"[{self.src_id}: {self.source_engine}]"


class GroundedFactPack:
    """Read-only, immutable collection of grounded financial facts with unique `[SRC-x]` IDs."""

    def __init__(
        self,
        ticker: str,
        company_name: str,
        currency: str,
        is_malaysia: bool,
        facts: list[FactRecord],
        as_of: str,
        provider_mode: str = "public_yfinance",
    ) -> None:
        ids = [f.src_id for f in facts]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate SRC IDs detected in GroundedFactPack.")
        self._ticker = str(ticker)
        self._company_name = str(company_name)
        self._currency = str(currency)
        self._is_malaysia = bool(is_malaysia)
        self._facts: tuple[FactRecord, ...] = tuple(facts)
        self._by_id: dict[str, FactRecord] = {f.src_id: f for f in self._facts}
        self._as_of = str(as_of)
        self._provider_mode = str(provider_mode)

    @property
    def ticker(self) -> str:
        return self._ticker

    @property
    def company_name(self) -> str:
        return self._company_name

    @property
    def currency(self) -> str:
        return self._currency

    @property
    def is_malaysia(self) -> bool:
        return self._is_malaysia

    @property
    def as_of(self) -> str:
        return self._as_of

    @property
    def provider_mode(self) -> str:
        return self._provider_mode

    @property
    def facts(self) -> tuple[FactRecord, ...]:
        return self._facts

    def valid_ids(self) -> set[str]:
        return set(self._by_id.keys())

    def get(self, src_id: str) -> FactRecord | None:
        return self._by_id.get(str(src_id).strip().upper())

    def find_by_label(self, keyword: str) -> FactRecord | None:
        kw = keyword.lower()
        for f in self._facts:
            if kw in f.label.lower():
                return f
        return None

    def by_category(self, category: str) -> list[FactRecord]:
        return [f for f in self._facts if f.category == category]

    def to_prompt_markdown(self, categories: tuple[str, ...] | None = None) -> str:
        """Render the read-only grounded fact pack for LLM system/user injection."""
        selected = [
            f for f in self._facts
            if categories is None or f.category in categories
        ]
        lines = [
            f"### IMMUTABLE GROUNDED FACT PACK — {self._company_name} ({self._ticker}) | As-Of: {self._as_of}",
            f"- Market Regime Rule: {'Bursa Malaysia (1 Lot = 100 Shares, NO single-stock options)' if self._is_malaysia else 'US Equity Market (Exchange single-stock options supported)'}",
            "- MANDATORY RULE: Cite ONLY the exact `[SRC-x]` IDs listed below. NEVER alter numbers or fabricate `[SRC-x]` IDs.",
            "",
        ]
        for f in selected:
            lines.append(f"- `{f.full_citation_tag}` **{f.label}**: {f.display_text}")
        return "\n".join(lines)

    def to_table_rows(self) -> list[dict[str, str]]:
        return [
            {
                "Source ID": f.src_id,
                "Engine": f.source_engine,
                "Category": f.category.upper(),
                "Metric / Fact": f.label,
                "Grounded Value": f.display_text,
                "As-Of": f.as_of,
            }
            for f in self._facts
        ]

    def to_audit_dict(self) -> dict[str, Any]:
        return {
            "ticker": self._ticker,
            "company_name": self._company_name,
            "currency": self._currency,
            "is_malaysia": self._is_malaysia,
            "as_of": self._as_of,
            "provider_mode": self._provider_mode,
            "fact_count": len(self._facts),
            "facts": [
                {
                    "src_id": f.src_id,
                    "category": f.category,
                    "source_engine": f.source_engine,
                    "label": f.label,
                    "display_text": f.display_text,
                    "numeric_value": f.numeric_value,
                }
                for f in self._facts
            ],
        }


def build_grounded_fact_pack(
    engine: Any,
    pipe: dict[str, Any],
    user_cash: float = 100000.0,
    user_shares: float = 0.0,
    macro_snapshot: dict[str, Any] | None = None,
    macro_events: list[dict[str, Any]] | None = None,
    attribution: dict[str, Any] | None = None,
    portfolio_diag: dict[str, Any] | None = None,
    data_provider: Any | None = None,
    as_of: str | None = None,
) -> GroundedFactPack:
    """
    Deterministically assemble an immutable GroundedFactPack from all verified Python calculation engines.
    Every hard metric gets a globally unique `[SRC-x]` ID.
    """
    as_of_str = as_of or datetime.date.today().isoformat()
    ticker = str(getattr(engine, "ticker", "UNKNOWN"))
    name = str(getattr(engine, "name", ticker))
    ccy = str(getattr(engine, "currency", "USD"))
    is_my = bool(getattr(engine, "is_malaysia", ticker.upper().endswith(".KL")))

    tech = pipe.get("tech") or {}
    opt_info = pipe.get("opt_info") or {}
    beneish = pipe.get("beneish") or {}
    pair_info = pipe.get("pair_info") or {}
    lens_card = pipe.get("lens_card") or {}

    facts: list[FactRecord] = []
    counter = 0

    def add_fact(
        category: str,
        source_engine: str,
        label: str,
        display_text: str,
        numeric_value: float | None = None,
        extra_numbers: list[float | None] | None = None,
        unit: str = "",
        is_ratio_pct: bool = False,
    ) -> str:
        nonlocal counter
        counter += 1
        sid = f"SRC-{counter}"
        nums = [numeric_value] + (extra_numbers or [])
        facts.append(
            FactRecord(
                src_id=sid,
                category=category,
                source_engine=source_engine,
                label=label,
                display_text=display_text,
                unit=unit,
                numeric_value=_safe_float(numeric_value),
                allowed_numbers=_expand_allowed_numbers(nums, is_ratio_pct=is_ratio_pct),
                as_of=as_of_str,
            )
        )
        return sid

    # ------------------------------------------------------------------
    # 0. Data Provider Provenance (Module D1)
    # ------------------------------------------------------------------
    prov_name = str(getattr(data_provider, "provider_name", "public_yfinance")) if data_provider is not None else "public_yfinance"
    prov_label = "Moomoo BYOK Hybrid (quote:read + yfinance fallback)" if "moomoo" in prov_name.lower() else "Public yfinance + Local Cache"
    spot_price = _safe_float(getattr(engine, "price", None)) or 0.0
    add_fact(
        category="provider",
        source_engine="DataProvider",
        label="Active Data Source & Spot Price",
        display_text=f"{prov_label} | Spot Price = {ccy} {spot_price:.2f} | Sector = {getattr(engine, 'sector', 'N/A')}",
        numeric_value=spot_price,
        unit=ccy,
    )

    # ------------------------------------------------------------------
    # 1. Equity Research & Valuation Engine Facts
    # ------------------------------------------------------------------
    fair_val = _safe_float(getattr(engine, "fair_val", None)) or 0.0
    mos_pct = _safe_float(pipe.get("mos_pct")) or 0.0
    model_name = str(getattr(engine, "model_name", "Primary Valuation Model"))
    add_fact(
        category="equity",
        source_engine="DCF_Engine",
        label="Primary Intrinsic Fair Value & Margin of Safety",
        display_text=f"{model_name}: {ccy} {fair_val:.2f} vs Spot {ccy} {spot_price:.2f} (MoS = {mos_pct:+.1f}%)",
        numeric_value=fair_val,
        extra_numbers=[spot_price, mos_pct],
        unit=ccy,
    )

    val_dcf = _safe_float(getattr(engine, "val_dcf", None))
    val_3stmt = _safe_float(getattr(engine, "val_3stmt_dcf", None))
    val_pe = _safe_float(getattr(engine, "val_pe", None))
    val_ddm = _safe_float(getattr(engine, "val_ddm", None))
    sub_models_parts = []
    sub_nums: list[float | None] = []
    if val_dcf is not None and val_dcf > 0:
        sub_models_parts.append(f"2-Stage DCF = {ccy} {val_dcf:.2f}")
        sub_nums.append(val_dcf)
    if val_3stmt is not None and val_3stmt > 0:
        sub_models_parts.append(f"3-Stmt Dynamic NWC DCF = {ccy} {val_3stmt:.2f}")
        sub_nums.append(val_3stmt)
    if val_pe is not None and val_pe > 0:
        sub_models_parts.append(f"Peer Comps P/E = {ccy} {val_pe:.2f}")
        sub_nums.append(val_pe)
    if val_ddm is not None and val_ddm > 0:
        sub_models_parts.append(f"DDM = {ccy} {val_ddm:.2f}")
        sub_nums.append(val_ddm)
    if sub_models_parts:
        add_fact(
            category="equity",
            source_engine="Valuation_CrossCheck",
            label="Multi-Model Valuation Triangulation",
            display_text=" | ".join(sub_models_parts),
            numeric_value=sub_nums[0] if sub_nums else None,
            extra_numbers=sub_nums,
            unit=ccy,
        )

    # Optional LBO outputs if attached on engine
    lbo_irr = _safe_float(getattr(engine, "lbo_irr", None))
    lbo_moic = _safe_float(getattr(engine, "lbo_moic", None))
    if lbo_irr is not None or lbo_moic is not None:
        lbo_txt = []
        if lbo_irr is not None:
            lbo_txt.append(f"LBO IRR = {lbo_irr * 100.0 if abs(lbo_irr) <= 2.0 else lbo_irr:.1f}%")
        if lbo_moic is not None:
            lbo_txt.append(f"MOIC = {lbo_moic:.2f}x")
        add_fact(
            category="equity",
            source_engine="LBO_Engine",
            label="LBO Sponsor Return Benchmark",
            display_text=" | ".join(lbo_txt),
            numeric_value=lbo_irr,
            extra_numbers=[lbo_moic],
            is_ratio_pct=True,
        )

    wacc_pct = (_safe_float(getattr(engine, "wacc", None)) or 0.09) * 100.0
    rf_pct = (_safe_float(getattr(engine, "rf", None)) or 0.04) * 100.0
    implied_g = _safe_float(pipe.get("implied_g_pct")) or 0.0
    add_fact(
        category="equity",
        source_engine="DCF_Engine",
        label="WACC Hurdle, Risk-Free Rate & Implied Growth",
        display_text=f"WACC = {wacc_pct:.2f}% | Rf = {rf_pct:.2f}% | Market-Implied Growth = {implied_g:.2f}%/yr",
        numeric_value=wacc_pct,
        extra_numbers=[rf_pct, implied_g],
        unit="%",
    )

    m_score = _safe_float(beneish.get("m_score"))
    if m_score is None:
        m_score = -2.50
    tata_pct = _safe_float(beneish.get("accruals_pct")) or 0.0
    b_status = str(beneish.get("status", "CLEAN"))
    add_fact(
        category="equity",
        source_engine="Beneish_Forensics",
        label="Beneish M-Score & Accruals Quality",
        display_text=f"M-Score = {m_score:.2f} (Threshold -1.78, Status = {b_status}) | Accruals TATA = {tata_pct:+.2f}%",
        numeric_value=m_score,
        extra_numbers=[tata_pct, -1.78, 1.78],
    )

    fcf_val = _safe_float(getattr(engine, "cf", None)) or 0.0
    fcf_b = fcf_val / 1e9
    div_yield = _safe_float(pipe.get("div_yield")) or 0.0
    dso = _safe_float(getattr(engine, "hist_dso", None)) or 0.0
    dio = _safe_float(getattr(engine, "hist_dio", None)) or 0.0
    dpo = _safe_float(getattr(engine, "hist_dpo", None)) or 0.0
    ccc = dso + dio - dpo
    add_fact(
        category="equity",
        source_engine="Financial_Statements",
        label="Free Cash Flow, Dividend Yield & Cash Conversion Cycle",
        display_text=f"FCF = {ccy} {fcf_b:.2f}B | Dividend Yield = {div_yield:.2f}% | CCC = {ccc:.0f} days (DSO={dso:.0f}, DIO={dio:.0f}, DPO={dpo:.0f})",
        numeric_value=fcf_b,
        extra_numbers=[div_yield, ccc, dso, dio, dpo],
    )

    target_mean = _safe_float(pipe.get("target_mean")) or spot_price
    ws_upside = _safe_float(pipe.get("ws_upside")) or 0.0
    add_fact(
        category="equity",
        source_engine="WallStreet_Consensus",
        label="Wall Street Consensus Target & Implied Upside",
        display_text=f"Consensus Mean Target = {ccy} {target_mean:.2f} ({ws_upside:+.1f}% vs Spot)",
        numeric_value=target_mean,
        extra_numbers=[ws_upside],
        unit=ccy,
    )

    # ------------------------------------------------------------------
    # 2. Macro Strategy & Market Structure Facts (Phase 1 Macro Regime + Calendar)
    # ------------------------------------------------------------------
    if macro_snapshot:
        comb_reg = str(macro_snapshot.get("combined_regime", "CAUTIOUS"))
        slow_reg = str(macro_snapshot.get("slow_regime", comb_reg))
        fast_shock = bool(macro_snapshot.get("fast_shock", False))
        exp_mult = _safe_float(macro_snapshot.get("exposure_multiplier")) or 0.70
        vix_lvl = _safe_float(macro_snapshot.get("vix_level")) or 20.0
        vix_pct = _safe_float(macro_snapshot.get("vix_percentile_1y")) or 50.0
        spy_26w = _safe_float(macro_snapshot.get("spy_26w_dist_pct")) or 0.0
        spy_3d = _safe_float(macro_snapshot.get("spy_3d_ret_pct")) or 0.0
        add_fact(
            category="macro",
            source_engine="Macro_Regime",
            label="Phase 1 Dual-Speed Macro Regime & VIX Radar",
            display_text=(
                f"Combined Regime = {comb_reg} (Slow = {slow_reg}, Fast 3D Shock = {fast_shock}) | "
                f"Risk Exposure Cap = {exp_mult*100:.0f}% ({exp_mult:.2f}x) | "
                f"VIX = {vix_lvl:.2f} (1Y Pct = {vix_pct:.1f}%) | SPY vs 26W MA = {spy_26w:+.2f}% | SPY 3D = {spy_3d:+.2f}%"
            ),
            numeric_value=vix_lvl,
            extra_numbers=[exp_mult, exp_mult * 100.0, vix_pct, spy_26w, spy_3d],
        )
    else:
        add_fact(
            category="macro",
            source_engine="Macro_Regime",
            label="Macro Discount Rate & Market Structure",
            display_text=(
                f"10Y Risk-Free Benchmark Rf = {rf_pct:.2f}% | "
                f"Exchange Structure = {'Bursa Malaysia (1 Lot = 100 Shares, No Single-Stock Options)' if is_my else 'US Equities (Options Enabled)'}"
            ),
            numeric_value=rf_pct,
            unit="%",
        )

    if macro_events:
        top_ev = macro_events[:3]
        ev_str = "; ".join(f"{e.get('event')} on {e.get('date')} ({e.get('days_until')}d)" for e in top_ev)
        ev_days = [_safe_float(e.get("days_until")) for e in top_ev]
        add_fact(
            category="macro",
            source_engine="Macro_Calendar",
            label="Upcoming High-Impact Macro Events (FOMC / CPI / NFP)",
            display_text=ev_str,
            numeric_value=ev_days[0] if ev_days else None,
            extra_numbers=ev_days,
        )

    earn_date = str(opt_info.get("earnings_date", "N/A"))
    days_to_earn = _safe_float(opt_info.get("days_to_earnings"))
    earn_alert = bool(opt_info.get("earnings_alert", False))
    imp_move = _safe_float(opt_info.get("implied_move_pct")) or 0.0
    add_fact(
        category="macro",
        source_engine="Earnings_Calendar",
        label="Next Earnings Date & Implied Event Move",
        display_text=(
            f"Earnings Date = {earn_date} (Days Away = {int(days_to_earn) if days_to_earn is not None else 'N/A'}, "
            f"IV Crush Alert = {earn_alert}) | ATM Straddle Implied Move = ±{imp_move:.1f}%"
        ),
        numeric_value=imp_move,
        extra_numbers=[days_to_earn],
    )

    news_list = pipe.get("news") or []
    if news_list:
        add_fact(
            category="macro",
            source_engine="Live_News_Feed",
            label="Recent Market Headlines",
            display_text=" | ".join([str(h)[:90] for h in news_list[:3]]),
        )

    # ------------------------------------------------------------------
    # 3. Quant Research Facts (Regime, Volatility, Options, Sizing, Attribution)
    # ------------------------------------------------------------------
    mkt_reg = str(tech.get("market_regime", "RANGE_MODE"))
    trend_txt = str(tech.get("trend", "NEUTRAL"))
    r2_20d = _safe_float(tech.get("r2_20d")) or 0.0
    ci_val = _safe_float(tech.get("choppiness_index")) or 50.0
    rsi_val = _safe_float(tech.get("rsi")) or 50.0
    hma_pct = (_safe_float(tech.get("hma_slope")) or 0.0) * 100.0
    vwap_rsi = _safe_float(tech.get("rolling_vwap_rsi")) or 50.0
    add_fact(
        category="quant",
        source_engine="Technical_Regime_Engine",
        label="3-State Market Regime, Trend Purity & Momentum",
        display_text=(
            f"Regime = {mkt_reg} ({trend_txt}) | 20D Trend R² = {r2_20d:.2f} | Choppiness CI = {ci_val:.1f} | "
            f"RSI(14) = {rsi_val:.1f} | HMA(55) Slope = {hma_pct:+.2f}% | 20D VWAP-RSI = {vwap_rsi:.1f}"
        ),
        numeric_value=r2_20d,
        extra_numbers=[ci_val, rsi_val, hma_pct, vwap_rsi],
    )

    garch_pct = (_safe_float(tech.get("garch_vol")) or _safe_float(tech.get("hv30")) or 0.25) * 100.0
    hv30_pct = (_safe_float(tech.get("hv30")) or 0.25) * 100.0
    atm_iv_pct = (_safe_float(opt_info.get("atm_iv")) or 0.25) * 100.0
    iv_ratio = _safe_float(opt_info.get("iv_hv_ratio")) or 1.0
    skew_pct = _safe_float(opt_info.get("skew")) or 0.0
    add_fact(
        category="quant",
        source_engine="GARCH_BS_Vol_Engine",
        label="GARCH(1,1) Forecast vs. Implied Volatility & Skew",
        display_text=(
            f"ATM IV = {atm_iv_pct:.1f}% vs GARCH(1,1) = {garch_pct:.1f}% (HV30 = {hv30_pct:.1f}%) | "
            f"IV/GARCH Ratio = {iv_ratio:.2f}x | Put-Call Skew = {skew_pct:+.1f}% | Front Expiry = {opt_info.get('expiry', '30D')}"
        ),
        numeric_value=atm_iv_pct,
        extra_numbers=[garch_pct, hv30_pct, iv_ratio, skew_pct],
    )

    score_100 = _safe_float(pipe.get("score_100", pipe.get("total_score"))) or 50.0
    wait_gate = bool(lens_card.get("wait_gate_triggered", score_100 < 66.0))
    alloc_pct = _safe_float(pipe.get("alloc_pct")) or 0.0
    full_kelly = _safe_float(pipe.get("full_kelly_pct", pipe.get("kelly_full_pct"))) or 0.0
    rr_ratio = _safe_float(pipe.get("rr_ratio")) or 1.5
    add_fact(
        category="quant",
        source_engine="AI_Agent_Lens_Kelly",
        label="AI Agent Lens 0-100 Scorecard & Half-Kelly Sizing",
        display_text=(
            f"Quant Rating = {pipe.get('final_rating', 'Hold')} ({pipe.get('trader_action', 'HOLD')}) | "
            f"Lens Score = {score_100:.1f}/100 (Gate >=66, Wait Triggered = {wait_gate}) | "
            f"Half-Kelly Allocation = {alloc_pct:.1f}% (Full Kelly = {full_kelly:.1f}%) | R/R = {rr_ratio:.2f}:1"
        ),
        numeric_value=score_100,
        extra_numbers=[alloc_pct, full_kelly, rr_ratio, 66.0, 100.0],
    )

    opt_strat_name = str(pipe.get("opt_strategy_name", "Spot / Defensive Overlay"))
    opt_detail = str(pipe.get("opt_action_detail", ""))
    add_fact(
        category="quant",
        source_engine="Derivatives_Overlay_Desk",
        label="Recommended Tactical Overlay & Account Context",
        display_text=(
            f"Strategy = {opt_strat_name} ({opt_detail}) | "
            f"Account Free Cash = {ccy} {user_cash:,.0f} | Current Shares Held = {user_shares:g}"
        ),
        numeric_value=_safe_float(user_cash),
        extra_numbers=[_safe_float(user_shares)],
    )

    beta_blume = _safe_float(getattr(engine, "beta", None)) or 1.0
    raw_beta = _safe_float(getattr(engine, "raw_beta", None)) or beta_blume
    jensen_alpha_pct = (_safe_float(getattr(engine, "alpha_annual", None)) or 0.0) * 100.0
    if attribution:
        attr_beta = _safe_float(attribution.get("beta")) or beta_blume
        attr_alpha = _safe_float(attribution.get("alpha_annual_pct")) or jensen_alpha_pct
        attr_b_contrib = _safe_float(attribution.get("beta_return_contrib_pct")) or 0.0
        attr_r2 = _safe_float(attribution.get("r_squared")) or 0.0
        add_fact(
            category="quant",
            source_engine="CAPM_Attribution",
            label="Beta vs. Alpha Return Attribution",
            display_text=(
                f"Blume Beta = {beta_blume:.2f} (Raw = {raw_beta:.2f}) | Annualized Alpha = {attr_alpha:+.2f}%/yr | "
                f"Market Beta Contrib = {attr_b_contrib:+.2f}%/yr | CAPM R² = {attr_r2:.3f}"
            ),
            numeric_value=attr_beta,
            extra_numbers=[beta_blume, raw_beta, attr_alpha, attr_b_contrib, attr_r2, jensen_alpha_pct],
        )
    else:
        add_fact(
            category="quant",
            source_engine="CAPM_Attribution",
            label="Stock Beta & Annualized Jensen Alpha",
            display_text=f"Blume Beta = {beta_blume:.2f} (Raw Beta = {raw_beta:.2f}) | Annualized Jensen's Alpha = {jensen_alpha_pct:+.1f}%/yr",
            numeric_value=beta_blume,
            extra_numbers=[raw_beta, jensen_alpha_pct],
        )

    # Optional Module B0 portfolio optimizer diagnostics
    if portfolio_diag and isinstance(portfolio_diag, dict) and not portfolio_diag.get("error"):
        tot_eq = _safe_float(portfolio_diag.get("total_equity"))
        curr_ret = _safe_float(portfolio_diag.get("curr_exp_ret"))
        tgt_ret = _safe_float(portfolio_diag.get("target_ret"))
        tgt_vol = _safe_float(portfolio_diag.get("target_vol"))
        if tot_eq is not None:
            add_fact(
                category="portfolio",
                source_engine="Portfolio_B0_Optimizer",
                label="Module B0 Personal Portfolio Context",
                display_text=(
                    f"Total Portfolio Equity = {portfolio_diag.get('currency', ccy)} {tot_eq:,.2f} | "
                    f"Current Exp Return = {(curr_ret or 0.0):.2f}% -> Target = {(tgt_ret or 0.0):.2f}% (Vol = {(tgt_vol or 0.0):.2f}%)"
                ),
                numeric_value=tot_eq,
                extra_numbers=[curr_ret, tgt_ret, tgt_vol],
            )

    # ------------------------------------------------------------------
    # 4. Risk Analysis Facts (Tail Risk, Support/Resistance, 3-Stage ATR Exit, Pairs)
    # ------------------------------------------------------------------
    mdd_pct = _safe_float(tech.get("mdd_pct")) or 0.0
    var95 = _safe_float(tech.get("var_95_pct")) or 0.0
    cvar95 = _safe_float(tech.get("cvar_95_pct")) or 0.0
    ulcer = _safe_float(tech.get("ulcer_index")) or 0.0
    panic_bd = bool(tech.get("panic_breakdown", False))
    add_fact(
        category="risk",
        source_engine="Tail_Risk_Engine",
        label="1Y Max Drawdown, 95% VaR/CVaR, Ulcer Index & M4 Knife Guard",
        display_text=(
            f"1Y Max Drawdown = {mdd_pct:.1f}% | 95% Daily VaR = {var95:.2f}% | 95% Daily CVaR = {cvar95:.2f}% | "
            f"Ulcer Index = {ulcer:.2f} | M4 Falling-Knife Breakdown = {panic_bd}"
        ),
        numeric_value=mdd_pct,
        extra_numbers=[var95, cvar95, ulcer],
    )

    entry_p = _safe_float(pipe.get("entry_price")) or spot_price
    stop_p = _safe_float(pipe.get("stop_loss")) or (spot_price * 0.92)
    tp_p = _safe_float(pipe.get("take_profit")) or (spot_price * 1.12)
    s2_trig = _safe_float(pipe.get("stage2_be_trigger")) or (entry_p * 1.04)
    s2_stop = _safe_float(pipe.get("stage2_be_stop")) or entry_p
    s3_trig = _safe_float(pipe.get("stage3_trail_trigger")) or (entry_p * 1.07)
    atr_val = _safe_float(tech.get("atr")) or 1.0
    add_fact(
        category="risk",
        source_engine="ThreeStage_ATR_Exit",
        label="3-Stage ATR Exit State Machine & Hard Invalidation Levels",
        display_text=(
            f"Entry = {ccy} {entry_p:.2f} | Stage 1 Hard Stop (2.2x ATR) = {ccy} {stop_p:.2f} | "
            f"Stage 2 Pre-BE Trigger (+1.5x ATR) = {ccy} {s2_trig:.2f} (Stop -> {ccy} {s2_stop:.2f}) | "
            f"Stage 3 Trailing Trigger (+2.5x ATR) = {ccy} {s3_trig:.2f} | Take-Profit = {ccy} {tp_p:.2f} | ATR(14) = {ccy} {atr_val:.2f}"
        ),
        numeric_value=stop_p,
        extra_numbers=[entry_p, tp_p, s2_trig, s2_stop, s3_trig, atr_val, atr_val * 1.8],
        unit=ccy,
    )

    sup_p = _safe_float(tech.get("support")) or (spot_price * 0.95)
    res_p = _safe_float(tech.get("resistance")) or (spot_price * 1.06)
    ma20 = _safe_float(tech.get("ma20")) or spot_price
    ma50 = _safe_float(tech.get("ma50")) or spot_price
    ma200 = _safe_float(tech.get("ma200")) or spot_price
    add_fact(
        category="risk",
        source_engine="Technical_Levels",
        label="Key Support, Resistance & Moving Averages",
        display_text=f"20D Support = {ccy} {sup_p:.2f} | 20D Resistance = {ccy} {res_p:.2f} | MA20 = {ma20:.2f}, MA50 = {ma50:.2f}, MA200 = {ma200:.2f}",
        numeric_value=sup_p,
        extra_numbers=[res_p, ma20, ma50, ma200],
        unit=ccy,
    )

    if pair_info and pair_info.get("long_tk"):
        l_not = _safe_float(pair_info.get("long_notional")) or 0.0
        s_not = _safe_float(pair_info.get("short_notional")) or 0.0
        add_fact(
            category="risk",
            source_engine="StatArb_Pairs_Hedge",
            label="Beta-Neutral Long-Short Hedge Pair",
            display_text=f"Long {pair_info.get('long_tk')} ({ccy} {l_not:,.0f}) / Short {pair_info.get('short_tk')} ({ccy} {s_not:,.0f})",
            numeric_value=l_not,
            extra_numbers=[s_not],
        )

    return GroundedFactPack(
        ticker=ticker,
        company_name=name,
        currency=ccy,
        is_malaysia=is_my,
        facts=facts,
        as_of=as_of_str,
        provider_mode=prov_name,
    )
