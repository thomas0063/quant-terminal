"""
quant_lab/research_lab/chanlun.py — Phase 3 Strictly Causal Chanlun Right-Side Structural Filter
==============================================================================================
Pure Python clean-room implementation inspired by `Ye-Yu-Mo/chanlun_pine` with ZERO future peek:
1. K-Line Containment Merging (`K线包含处理`) — strictly bar-by-bar using prior merged direction only.
2. Strictly Confirmed Fractals (`已确认分型`) — a top/bottom fractal centered at merged bar `m-1`
   is ONLY confirmed and emitted after merged bar `m` closes (ZERO 1-bar look-ahead!).
3. Strokes (`笔`) — alternating confirmed Top/Bottom fractals with >= 4 merged bars span and valid
   high/low separation.
4. Central Pivots (`中枢`) — overlapping zone [ZD, ZG] of 3 consecutive completed strokes.
5. MACD Area Divergence (`背驰`) & Right-Side Buy-1 / Buy-2 / Buy-3 Structural Quality Score in [-1, +1]
   designed specifically as a right-side timing filter in T_t.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class _MergedBar:
    idx: int
    high: float
    low: float
    close: float
    direction: int  # +1 up, -1 down


@dataclass
class _Fractal:
    merged_pos: int
    raw_confirm_idx: int
    kind: int       # +1 top fractal, -1 bottom fractal
    price: float


@dataclass
class _Stroke:
    start_kind: int
    end_kind: int   # +1 upward stroke ending at top, -1 downward stroke ending at bottom
    start_price: float
    end_price: float
    start_raw_idx: int
    end_raw_idx: int
    macd_area: float


def compute_causal_chanlun_signals(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """
    Run the strictly causal bar-by-bar Chanlun state machine over an OHLCV DataFrame.
    Guarantee: Output at row `t` depends EXCLUSIVELY on rows `0..t`. Any perturbation to rows `> t`
    produces 0.0 change on rows `0..t`.
    """
    df = ohlcv.sort_index().copy()
    close = pd.to_numeric(df["Close"], errors="coerce").ffill().values.astype(float)
    high = pd.to_numeric(df["High"], errors="coerce").ffill().values.astype(float) if "High" in df.columns else close.copy()
    low = pd.to_numeric(df["Low"], errors="coerce").ffill().values.astype(float) if "Low" in df.columns else close.copy()
    n = len(close)

    # Strictly causal MACD(12, 26, 9) histogram for divergence (背驰) area measurement
    c_s = pd.Series(close, index=df.index)
    ema12 = c_s.ewm(span=12, adjust=False).mean()
    ema26 = c_s.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    macd_hist = (2.0 * (dif - dea)).fillna(0.0).values.astype(float)

    merged: list[_MergedBar] = []
    fractals: list[_Fractal] = []
    strokes: list[_Stroke] = []

    pivot_zd = np.full(n, np.nan, dtype=float)
    pivot_zg = np.full(n, np.nan, dtype=float)
    signal_type = np.zeros(n, dtype=int)      # +3 Buy3, +2 Buy2, +1 Buy1(Div), 0 Neutral, -1 Sell/Breakdown
    quality_score = np.zeros(n, dtype=float)  # Strictly causal structural quality in [-1.0, +1.0]
    timing_mult = np.ones(n, dtype=float)     # T_t weight multiplier in [0.50, 1.15]

    active_zd = math.nan
    active_zg = math.nan
    last_buy_level = 0
    last_bull_div = False
    last_bear_div = False

    for t in range(n):
        ht = float(high[t])
        lt = float(low[t])
        ct = float(close[t])
        if not (math.isfinite(ht) and math.isfinite(lt) and math.isfinite(ct)):
            continue
        if ht < lt:
            ht, lt = lt, ht

        # Step 1: Strictly causal K-line containment processing (K线包含处理)
        if not merged:
            merged.append(_MergedBar(idx=t, high=ht, low=lt, close=ct, direction=1))
        else:
            prev = merged[-1]
            contained = (ht <= prev.high and lt >= prev.low) or (ht >= prev.high and lt <= prev.low)
            if contained:
                if prev.direction >= 0:
                    prev.high = max(prev.high, ht)
                    prev.low = max(prev.low, lt)
                else:
                    prev.high = min(prev.high, ht)
                    prev.low = min(prev.low, lt)
                prev.close = ct
                prev.idx = t
            else:
                new_dir = 1 if (ht > prev.high and lt > prev.low) else (-1 if (ht < prev.high and lt < prev.low) else prev.direction)
                merged.append(_MergedBar(idx=t, high=ht, low=lt, close=ct, direction=new_dir))

        # Step 2: Strictly confirmed fractals (emitted ONLY once right bar merged[-1] has closed!)
        if len(merged) >= 3:
            b0, b1, b2 = merged[-3], merged[-2], merged[-1]
            m_pos = len(merged) - 2
            is_top = (b1.high > b0.high) and (b1.high > b2.high) and (b1.low >= b0.low or b1.low >= b2.low)
            is_bot = (b1.low < b0.low) and (b1.low < b2.low) and (b1.high <= b0.high or b1.high <= b2.high)

            cand_frac: _Fractal | None = None
            if is_top and not is_bot:
                cand_frac = _Fractal(merged_pos=m_pos, raw_confirm_idx=t, kind=1, price=b1.high)
            elif is_bot and not is_top:
                cand_frac = _Fractal(merged_pos=m_pos, raw_confirm_idx=t, kind=-1, price=b1.low)

            if cand_frac is not None:
                if not fractals:
                    fractals.append(cand_frac)
                else:
                    last_f = fractals[-1]
                    if cand_frac.kind == last_f.kind:
                        # Update extreme of same-type fractal only if more extreme
                        if (cand_frac.kind == 1 and cand_frac.price > last_f.price) or (
                            cand_frac.kind == -1 and cand_frac.price < last_f.price
                        ):
                            fractals[-1] = cand_frac
                    else:
                        # Step 3: Stroke formation (笔): require >= 4 merged bars span + non-overlapping extreme
                        span = cand_frac.merged_pos - last_f.merged_pos
                        valid_dir = (cand_frac.kind == 1 and cand_frac.price > last_f.price) or (
                            cand_frac.kind == -1 and cand_frac.price < last_f.price
                        )
                        if span >= 4 and valid_dir:
                            seg_macd = macd_hist[last_f.raw_confirm_idx : t + 1]
                            area = float(np.sum(np.abs(seg_macd))) if len(seg_macd) > 0 else 0.0
                            new_stroke = _Stroke(
                                start_kind=last_f.kind,
                                end_kind=cand_frac.kind,
                                start_price=last_f.price,
                                end_price=cand_frac.price,
                                start_raw_idx=last_f.raw_confirm_idx,
                                end_raw_idx=t,
                                macd_area=area,
                            )
                            # Step 5a: MACD area divergence check (背驰) against previous same-direction stroke
                            prev_same = [s for s in strokes if s.end_kind == new_stroke.end_kind]
                            if prev_same:
                                ps = prev_same[-1]
                                if new_stroke.end_kind == -1:
                                    # Bullish bottom divergence: lower price low with smaller downward MACD area
                                    last_bull_div = (new_stroke.end_price <= ps.end_price * 1.01) and (new_stroke.macd_area < ps.macd_area * 0.85)
                                    last_bear_div = False
                                else:
                                    # Bearish top divergence: higher price high with smaller upward MACD area
                                    last_bear_div = (new_stroke.end_price >= ps.end_price * 0.99) and (new_stroke.macd_area < ps.macd_area * 0.85)
                                    last_bull_div = False

                            strokes.append(new_stroke)
                            fractals.append(cand_frac)

                            # Step 4: Central Pivot (中枢) from last 3 completed strokes
                            if len(strokes) >= 3:
                                s1, s2, s3 = strokes[-3], strokes[-2], strokes[-1]
                                lo_band = max(min(s1.start_price, s1.end_price), min(s2.start_price, s2.end_price), min(s3.start_price, s3.end_price))
                                hi_band = min(max(s1.start_price, s1.end_price), max(s2.start_price, s2.end_price), max(s3.start_price, s3.end_price))
                                if hi_band > lo_band:
                                    active_zd = lo_band
                                    active_zg = hi_band

                            # Step 5b: Right-side Buy-1 / Buy-2 / Buy-3 signal classification
                            if new_stroke.end_kind == -1:
                                if math.isfinite(active_zg) and new_stroke.end_price >= active_zg:
                                    last_buy_level = 3  # Third Buy (三买): pullback holds above pivot top ZG
                                elif len(prev_same) >= 1 and new_stroke.end_price > prev_same[-1].end_price:
                                    last_buy_level = 2  # Second Buy (二买): higher confirmed low
                                elif last_bull_div:
                                    last_buy_level = 1  # First Buy (一买): confirmed MACD divergence bottom
                                else:
                                    last_buy_level = 0
                            else:
                                if last_bear_div:
                                    last_buy_level = -1  # Confirmed top divergence warning

        # Emit strictly causal structural state at close `t`
        pivot_zd[t] = active_zd
        pivot_zg[t] = active_zg

        score = 0.0
        sig_code = 0
        if math.isfinite(active_zd) and math.isfinite(active_zg):
            if ct > active_zg:
                # Above pivot top ZG: right-side strength
                score = 0.85 if last_buy_level == 3 else (0.65 if last_buy_level >= 1 else 0.45)
                sig_code = 3 if last_buy_level == 3 else 2
                if last_bear_div:
                    score -= 0.35
            elif ct < active_zd:
                # Below pivot bottom ZD: weak / breakdown unless confirmed divergence bottom
                if last_bull_div and ct >= fractals[-1].price * 1.005:
                    score = 0.30
                    sig_code = 1
                else:
                    score = -0.75
                    sig_code = -1
            else:
                # Inside pivot oscillation box [ZD, ZG]
                mid = 0.5 * (active_zd + active_zg)
                score = 0.20 if ct >= mid else -0.15
                sig_code = 1 if last_buy_level in (1, 2) else 0
        elif last_buy_level > 0:
            score = 0.35
            sig_code = last_buy_level
        elif last_buy_level < 0:
            score = -0.40
            sig_code = -1

        quality_score[t] = float(np.clip(score, -1.0, 1.0))
        signal_type[t] = int(sig_code)
        # Right-side filter multiplier for T_t: overweight clean Buy-2/3 structure, trim breakdown
        if score >= 0.45:
            timing_mult[t] = 1.10
        elif score <= -0.45:
            timing_mult[t] = 0.55
        else:
            timing_mult[t] = 0.90

    return pd.DataFrame(
        {
            "chanlun_zd": pivot_zd,
            "chanlun_zg": pivot_zg,
            "chanlun_signal": signal_type,
            "chanlun_quality": quality_score,
            "chanlun_timing_mult": timing_mult,
        },
        index=df.index,
    )
