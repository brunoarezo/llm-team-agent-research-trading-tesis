import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_sma": (10, 80, "int"),
    "band_atr_mult": (0.5, 3.5, "float"),
    "trend_sma": (50, 250, "int"),
    "max_hold": (3, 30, "int"),
}


def _atr(df, period):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=period, min_periods=period).mean()


def indicators(df, lookback_sma, band_atr_mult, trend_sma, max_hold):
    close = df["close"]

    sma_lb = close.rolling(window=lookback_sma, min_periods=lookback_sma).mean()
    atr14 = _atr(df, 14)
    lower_band = sma_lb - band_atr_mult * atr14

    sma_trend = close.rolling(window=trend_sma, min_periods=trend_sma).mean()
    slope_shift = max(1, int(trend_sma / 4))
    sma_trend_prev = sma_trend.shift(slope_shift)
    trend_slope = sma_trend - sma_trend_prev
    trend_up = trend_slope > 0

    out = pd.DataFrame(index=df.index)
    out["sma_lb"] = sma_lb
    out["atr14"] = atr14
    out["lower_band"] = lower_band
    out["sma_trend"] = sma_trend
    out["sma_trend_prev"] = sma_trend_prev
    out["trend_slope"] = trend_slope
    out["trend_up"] = trend_up.astype(float)
    out["dist_to_band"] = close - lower_band
    out["dist_to_target"] = close - sma_lb
    return out


def generate_signals(df, lookback_sma, band_atr_mult, trend_sma, max_hold):
    close = df["close"]

    sma_lb = close.rolling(window=lookback_sma, min_periods=lookback_sma).mean()
    atr14 = _atr(df, 14)
    lower_band = sma_lb - band_atr_mult * atr14

    sma_trend = close.rolling(window=trend_sma, min_periods=trend_sma).mean()
    slope_shift = max(1, int(trend_sma / 4))
    sma_trend_prev = sma_trend.shift(slope_shift)
    trend_up = sma_trend > sma_trend_prev

    valid = sma_lb.notna() & atr14.notna() & lower_band.notna() & sma_trend.notna() & sma_trend_prev.notna()

    entries = (close < lower_band) & trend_up & valid
    entries = entries.fillna(False)

    target_exit = (close > sma_lb) & sma_lb.notna()
    target_exit = target_exit.fillna(False)

    idx = np.arange(len(df))
    entry_positions = pd.Series(
        np.where(entries.to_numpy(), idx, np.nan), index=df.index
    ).ffill()
    bars_since_entry = idx - entry_positions.to_numpy()
    has_entry_history = entry_positions.notna().to_numpy()
    time_exit_arr = has_entry_history & (bars_since_entry >= max_hold)
    time_exit = pd.Series(time_exit_arr, index=df.index)

    exits = (target_exit | time_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits