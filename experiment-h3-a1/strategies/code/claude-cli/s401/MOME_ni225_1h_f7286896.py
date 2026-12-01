import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_bars": (6, 60, "int"),
    "trend_ma": (20, 220, "int"),
    "vol_window": (10, 80, "int"),
    "hold_bars": (6, 96, "int"),
}


def indicators(df, lookback_bars, trend_ma, vol_window, hold_bars):
    close = df["close"]

    cum_return = close / close.shift(lookback_bars) - 1.0
    ma = close.rolling(trend_ma, min_periods=trend_ma).mean()

    bar_returns = close.pct_change()
    rolling_std = bar_returns.rolling(vol_window, min_periods=vol_window).std()
    vol_median = rolling_std.rolling(200, min_periods=200).median()

    out = pd.DataFrame(index=df.index)
    out["cum_return"] = cum_return
    out["ma"] = ma
    out["close_above_ma"] = close - ma
    out["rolling_std"] = rolling_std
    out["vol_median"] = vol_median
    out["vol_contained"] = vol_median - rolling_std
    return out


def generate_signals(df, lookback_bars, trend_ma, vol_window, hold_bars):
    ind = indicators(df, lookback_bars, trend_ma, vol_window, hold_bars)

    momentum_up = ind["cum_return"] > 0
    above_trend = ind["close_above_ma"] > 0
    vol_contained = ind["vol_contained"] > 0

    raw_entry = momentum_up & above_trend & vol_contained
    raw_entry = raw_entry.fillna(False)

    close = df["close"]
    ma = ind["ma"]
    below_ma = (close < ma).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_vals = raw_entry.to_numpy()
    below_ma_vals = below_ma.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if below_ma_vals[i] or bars_held >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits