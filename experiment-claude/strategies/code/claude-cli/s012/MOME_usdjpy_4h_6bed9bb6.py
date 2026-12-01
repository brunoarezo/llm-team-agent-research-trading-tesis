import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_period": (10, 60, "int"),
    "entry_percentile": (0.75, 0.99, "float"),
    "exit_percentile": (0.20, 0.80, "float"),
    "trend_sma_period": (50, 250, "int"),
    "max_hold_bars": (5, 40, "int"),
}


def indicators(df, range_period, entry_percentile, exit_percentile, trend_sma_period, max_hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    range_high = high.rolling(window=range_period, min_periods=range_period).max()
    range_low = low.rolling(window=range_period, min_periods=range_period).min()
    range_width = range_high - range_low

    close_position = (close - range_low) / range_width.replace(0, np.nan)

    entry_level = range_low + entry_percentile * range_width
    exit_level = range_low + exit_percentile * range_width

    trend_sma = close.rolling(window=trend_sma_period, min_periods=trend_sma_period).mean()

    out = pd.DataFrame(index=df.index)
    out["range_high"] = range_high
    out["range_low"] = range_low
    out["range_width"] = range_width
    out["close_position"] = close_position
    out["entry_level"] = entry_level
    out["exit_level"] = exit_level
    out["trend_sma"] = trend_sma
    return out


def generate_signals(df, range_period, entry_percentile, exit_percentile, trend_sma_period, max_hold_bars):
    ind = indicators(df, range_period, entry_percentile, exit_percentile, trend_sma_period, max_hold_bars)

    close = df["close"]

    valid = ind["range_width"].notna() & ind["trend_sma"].notna()
    entry_cond = valid & (close >= ind["entry_level"]) & (close > ind["trend_sma"])
    exit_cond_price = close < ind["exit_level"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_cond_arr = entry_cond.to_numpy()
    exit_cond_arr = exit_cond_price.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if exit_cond_arr[i] or bars_held >= max_hold_bars:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_cond_arr[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits