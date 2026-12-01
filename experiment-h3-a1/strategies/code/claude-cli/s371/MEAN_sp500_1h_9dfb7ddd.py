import pandas as pd
import numpy as np

PARAM_SPACE = {
    "q": (0.1, 0.4, "float"),
    "ma_len": (10, 60, "int"),
    "trend_len": (20, 100, "int"),
    "trend_lookback": (5, 30, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, q, ma_len, trend_len, trend_lookback, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    bar_range = high - low
    low_quartile_level = low + q * bar_range

    sma_fast = close.rolling(window=ma_len, min_periods=ma_len).mean()
    sma_trend = close.rolling(window=trend_len, min_periods=trend_len).mean()
    sma_trend_shifted = sma_trend.shift(trend_lookback)
    trend_rising = sma_trend > sma_trend_shifted

    close_in_low_quartile = close <= low_quartile_level

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["low_quartile_level"] = low_quartile_level
    out["sma_fast"] = sma_fast
    out["sma_trend"] = sma_trend
    out["sma_trend_shifted"] = sma_trend_shifted
    out["trend_rising"] = trend_rising.astype(float)
    out["close_in_low_quartile"] = close_in_low_quartile.astype(float)
    out["close_below_sma_fast"] = (close < sma_fast).astype(float)

    return out


def generate_signals(df, q, ma_len, trend_len, trend_lookback, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, q, ma_len, trend_len, trend_lookback, hold_max)

    close_in_low_quartile = ind["close_in_low_quartile"].astype(bool)
    close_below_sma = ind["close_below_sma_fast"].astype(bool)
    trend_rising = ind["trend_rising"].astype(bool)

    two_bars_low_quartile = close_in_low_quartile & close_in_low_quartile.shift(1)

    entries = two_bars_low_quartile & close_below_sma & trend_rising
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_bar_high = np.nan
    sma_fast = ind["sma_fast"]

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_cond = False

            if not np.isnan(sma_fast.iloc[i]) and close.iloc[i] > sma_fast.iloc[i]:
                exit_cond = True
            if not np.isnan(entry_bar_high) and close.iloc[i] > entry_bar_high:
                exit_cond = True
            if bars_held >= hold_max:
                exit_cond = True

            if exit_cond:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_bar_high = np.nan
            else:
                if entries.iloc[i]:
                    entries.iloc[i] = False
        else:
            if entries.iloc[i]:
                in_position = True
                entry_idx = i
                entry_bar_high = high.iloc[i]

    return entries, exits