"""
quant_lab/research_lab/feature_library.py — Phase 3 Task 3B: Pine-Compatible Causal Feature Pool
================================================================================================
Implements 22 strictly causal (Point-in-Time, X <= t), Pine Script semantic-compatible technical
features in pure NumPy/Pandas with ZERO external compiler or heavy repository dependencies.
Includes an optional `has_pynecore_runtime()` hook for local PyneCore extensibility while running
100% natively in standard Python 3.11–3.14 / Streamlit Cloud environments.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def has_pynecore_runtime() -> bool:
    """Optional runtime detection hook for local `pynecore` installation (never required)."""
    try:
        import pynecore  # type: ignore[import-not-found]  # noqa: F401
        return True
    except Exception:
        return False


def _pine_rma(series: pd.Series, length: int) -> pd.Series:
    """Pine Script `ta.rma(src, length)` — Wilder's causal exponential moving average (alpha = 1/length)."""
    return series.ewm(alpha=1.0 / float(max(length, 1)), adjust=False, min_periods=max(length, 1)).mean()


def _pine_ema(series: pd.Series, length: int) -> pd.Series:
    """Pine Script `ta.ema(src, length)` — causal EMA (alpha = 2/(length+1))."""
    return series.ewm(span=max(length, 1), adjust=False, min_periods=max(length, 1)).mean()


FEATURE_CATALOG: dict[str, str] = {
    "ema_dev_20": "Short-term trend deviation: (Close - EMA20) / EMA20",
    "ema_dev_50": "Medium-term trend deviation: (Close - EMA50) / EMA50",
    "ma_cross_20_60": "Intermediate trend slope: (EMA20 - EMA60) / Close",
    "wilder_rsi_14": "Pine ta.rsi(14) Wilder RSI momentum oscillator scaled to [-1, +1]",
    "macd_hist_12_26_9": "Normalized MACD(12,26,9) histogram acceleration",
    "atr_norm_14": "Pine ta.atr(14) / Close normalized volatility regime",
    "donchian_pos_20": "20-day Donchian channel breakout position [0, 1]",
    "bb_pct_b_20": "20-day Bollinger %B mean-reversion / breakout oscillator",
    "bb_width_20": "20-day Bollinger Bandwidth volatility compression measure",
    "adx_14": "Pine ta.dmi(14,14) Average Directional Index (trend strength)",
    "roc_21": "21-day (1M) price rate-of-change",
    "roc_63": "63-day (3M) price rate-of-change",
    "roc_126": "126-day (6M) intermediate momentum",
    "mom_12_1": "Classic Jegadeesh-Titman 12M-1M skip-month momentum",
    "vol_ratio_10_60": "Short-to-medium realized volatility expansion ratio (Std10 / Std60)",
    "downside_vol_21": "21-day annualized downside semideviation",
    "zscore_close_20": "20-day rolling close z-score (mean-reversion stretch)",
    "kaufman_er_14": "14-day Kaufman Efficiency Ratio (signal-to-noise trend efficiency)",
    "sharpe_63": "63-day risk-adjusted rolling return (volatility-scaled momentum)",
    "obv_slope_20": "20-day normalized On-Balance Volume accumulation trend",
    "hl_range_20": "20-day average normalized intraday high-low range",
    "skew_63": "63-day rolling daily return skewness (tail asymmetry)",
}


def compute_single_asset_features(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all 22 strictly causal Pine-compatible features for a single OHLCV DataFrame.
    Guarantees zero look-ahead: row `t` depends ONLY on rows `0..t`.
    """
    df = ohlcv.sort_index().copy()
    close = pd.to_numeric(df["Close"], errors="coerce").ffill()
    high = pd.to_numeric(df["High"], errors="coerce").ffill() if "High" in df.columns else close
    low = pd.to_numeric(df["Low"], errors="coerce").ffill() if "Low" in df.columns else close
    vol = pd.to_numeric(df["Volume"], errors="coerce").fillna(0.0) if "Volume" in df.columns else pd.Series(0.0, index=df.index)

    ret = close.pct_change().replace([np.inf, -np.inf], np.nan)
    c_safe = close.replace(0.0, np.nan)

    # 1-3. EMA Trend family
    ema12 = _pine_ema(close, 12)
    ema20 = _pine_ema(close, 20)
    ema26 = _pine_ema(close, 26)
    ema50 = _pine_ema(close, 50)
    ema60 = _pine_ema(close, 60)

    ema_dev_20 = (close - ema20) / ema20.replace(0.0, np.nan)
    ema_dev_50 = (close - ema50) / ema50.replace(0.0, np.nan)
    ma_cross_20_60 = (ema20 - ema60) / c_safe

    # 4. Pine Wilder RSI(14) scaled to [-1, +1]
    diff = close.diff()
    up = diff.clip(lower=0.0)
    dn = (-diff).clip(lower=0.0)
    rs = _pine_rma(up, 14) / _pine_rma(dn, 14).replace(0.0, np.nan)
    rsi_14 = 100.0 - (100.0 / (1.0 + rs))
    wilder_rsi_14 = (rsi_14 - 50.0) / 50.0

    # 5. MACD(12,26,9) Histogram normalized by price
    macd_line = ema12 - ema26
    macd_sig = _pine_ema(macd_line, 9)
    macd_hist_12_26_9 = (macd_line - macd_sig) / c_safe

    # 6. Pine ATR(14) normalized
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr14 = _pine_rma(tr, 14)
    atr_norm_14 = atr14 / c_safe

    # 7. Donchian Channel(20)
    hi20 = high.rolling(20, min_periods=20).max()
    lo20 = low.rolling(20, min_periods=20).min()
    donchian_pos_20 = (close - lo20) / (hi20 - lo20).replace(0.0, np.nan)

    # 8-9. Bollinger Bands(20, 2)
    sma20 = close.rolling(20, min_periods=20).mean()
    std20 = close.rolling(20, min_periods=20).std(ddof=1)
    upper20 = sma20 + 2.0 * std20
    lower20 = sma20 - 2.0 * std20
    bb_pct_b_20 = (close - lower20) / (upper20 - lower20).replace(0.0, np.nan)
    bb_width_20 = (upper20 - lower20) / sma20.replace(0.0, np.nan)

    # 10. Pine DMI / ADX(14)
    up_move = high.diff()
    dn_move = -low.diff()
    plus_dm = pd.Series(np.where((up_move > dn_move) & (up_move > 0.0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((dn_move > up_move) & (dn_move > 0.0), dn_move, 0.0), index=df.index)
    plus_di = 100.0 * _pine_rma(plus_dm, 14) / atr14.replace(0.0, np.nan)
    minus_di = 100.0 * _pine_rma(minus_dm, 14) / atr14.replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    adx_14 = _pine_rma(dx, 14) / 100.0

    # 11-14. Multi-Horizon Momentum
    roc_21 = close.pct_change(21)
    roc_63 = close.pct_change(63)
    roc_126 = close.pct_change(126)
    mom_12_1 = (close.shift(21) / close.shift(252).replace(0.0, np.nan)) - 1.0

    # 15-16. Volatility regime
    std10 = ret.rolling(10, min_periods=10).std(ddof=1)
    std60 = ret.rolling(60, min_periods=60).std(ddof=1)
    vol_ratio_10_60 = std10 / std60.replace(0.0, np.nan)
    neg_ret = ret.clip(upper=0.0)
    downside_vol_21 = np.sqrt((neg_ret ** 2).rolling(21, min_periods=21).mean()) * np.sqrt(252.0)

    # 17. Z-Score stretch
    zscore_close_20 = (close - sma20) / std20.replace(0.0, np.nan)

    # 18. Kaufman Efficiency Ratio(14)
    net_chg_14 = (close - close.shift(14)).abs()
    sum_abs_14 = close.diff().abs().rolling(14, min_periods=14).sum()
    kaufman_er_14 = net_chg_14 / sum_abs_14.replace(0.0, np.nan)

    # 19. Rolling 63D Risk-Adjusted Momentum
    mean63 = ret.rolling(63, min_periods=63).mean()
    std63 = ret.rolling(63, min_periods=63).std(ddof=1)
    sharpe_63 = (mean63 / std63.replace(0.0, np.nan)) * np.sqrt(252.0)

    # 20. Normalized OBV 20D accumulation slope
    signed_vol = np.sign(close.diff().fillna(0.0)) * vol
    vol_sum_20 = vol.rolling(20, min_periods=20).sum().replace(0.0, np.nan)
    obv_slope_20 = signed_vol.rolling(20, min_periods=20).sum() / vol_sum_20
    # Fallback cleanly to signed return ratio when index has zero volume
    if obv_slope_20.dropna().empty:
        obv_slope_20 = np.sign(ret.fillna(0.0)).rolling(20, min_periods=20).mean()

    # 21. Normalized intraday range
    hl_range_20 = ((high - low).abs() / c_safe).rolling(20, min_periods=20).mean()

    # 22. Rolling 63D Skewness
    skew_63 = ret.rolling(63, min_periods=63).skew()

    out = pd.DataFrame(
        {
            "ema_dev_20": ema_dev_20,
            "ema_dev_50": ema_dev_50,
            "ma_cross_20_60": ma_cross_20_60,
            "wilder_rsi_14": wilder_rsi_14,
            "macd_hist_12_26_9": macd_hist_12_26_9,
            "atr_norm_14": atr_norm_14,
            "donchian_pos_20": donchian_pos_20,
            "bb_pct_b_20": bb_pct_b_20,
            "bb_width_20": bb_width_20,
            "adx_14": adx_14,
            "roc_21": roc_21,
            "roc_63": roc_63,
            "roc_126": roc_126,
            "mom_12_1": mom_12_1,
            "vol_ratio_10_60": vol_ratio_10_60,
            "downside_vol_21": downside_vol_21,
            "zscore_close_20": zscore_close_20,
            "kaufman_er_14": kaufman_er_14,
            "sharpe_63": sharpe_63,
            "obv_slope_20": obv_slope_20,
            "hl_range_20": hl_range_20,
            "skew_63": skew_63,
        },
        index=df.index,
    )
    return out.replace([np.inf, -np.inf], np.nan)


def build_feature_panel(ohlcv_map: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """
    Build aligned cross-sectional panels `{feature_name: DataFrame(dates x symbols)}` and `close_df`
    from a dict of `{symbol: OHLCV DataFrame}`. Strictly causal per asset & aligned by outer index ffill.
    """
    symbols = list(ohlcv_map.keys())
    per_sym_feats: dict[str, pd.DataFrame] = {}
    close_cols: dict[str, pd.Series] = {}

    for sym in symbols:
        df = ohlcv_map[sym].sort_index()
        per_sym_feats[sym] = compute_single_asset_features(df)
        close_cols[sym] = pd.to_numeric(df["Close"], errors="coerce")

    close_df = pd.DataFrame(close_cols).sort_index().ffill().dropna(how="any")
    aligned_index = close_df.index

    panel: dict[str, pd.DataFrame] = {}
    for feat_name in FEATURE_CATALOG:
        panel[feat_name] = pd.DataFrame(
            {sym: per_sym_feats[sym][feat_name].reindex(aligned_index) for sym in symbols},
            index=aligned_index,
        )
    return panel, close_df
