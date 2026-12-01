import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_mult": (1.2, 3.5, "float"),
    "n_atr": (10, 40, "int"),
    "n_tend": (20, 80, "int"),
    "hold_max": (5, 40, "int"),
    "stop_mult": (0.3, 1.0, "float"),
}


def indicators(df, rango_mult, n_atr, n_tend, hold_max, stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low
    avg_range = bar_range.rolling(window=n_atr, min_periods=n_atr).mean()
    midpoint = (high + low) / 2.0
    trend_ma = close.rolling(window=n_tend, min_periods=n_tend).mean()
    exit_ma = close.rolling(window=n_atr, min_periods=n_atr).mean()

    range_expansion_ratio = bar_range / avg_range
    close_above_mid = close - midpoint
    close_below_trend = trend_ma - close

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["avg_range"] = avg_range
    out["midpoint"] = midpoint
    out["trend_ma"] = trend_ma
    out["exit_ma"] = exit_ma
    out["range_expansion_ratio"] = range_expansion_ratio
    out["close_above_mid"] = close_above_mid
    out["close_below_trend"] = close_below_trend

    return out


def generate_signals(df, rango_mult, n_atr, n_tend, hold_max, stop_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, rango_mult, n_atr, n_tend, hold_max, stop_mult)

    bar_range = ind["bar_range"]
    avg_range = ind["avg_range"]
    midpoint = ind["midpoint"]
    trend_ma = ind["trend_ma"]
    exit_ma = ind["exit_ma"]

    valid = avg_range.notna() & trend_ma.notna() & exit_ma.notna() & (avg_range > 0)

    expansion = bar_range > (rango_mult * avg_range)
    close_above_midpoint = close > midpoint
    close_below_trend = close < trend_ma

    entry_signal = expansion & close_above_midpoint & close_below_trend & valid
    entry_signal = entry_signal.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    entry_range = np.nan
    bars_held = 0

    close_vals = close.values
    low_vals = low.values
    exit_ma_vals = exit_ma.values
    entry_signal_vals = entry_signal.values
    bar_range_vals = bar_range.values

    for i in range(n):
        if not in_position:
            if entry_signal_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_low = low_vals[i]
                entry_range = bar_range_vals[i]
                bars_held = 0
        else:
            bars_held += 1

            stop_level = entry_low - stop_mult * entry_range

            cond_tp = (not np.isnan(exit_ma_vals[i])) and (close_vals[i] > exit_ma_vals[i])
            cond_time = bars_held >= hold_max
            cond_stop = close_vals[i] < stop_level

            if cond_tp or cond_time or cond_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
                entry_range = np.nan
                bars_held = 0

    return entries, exits