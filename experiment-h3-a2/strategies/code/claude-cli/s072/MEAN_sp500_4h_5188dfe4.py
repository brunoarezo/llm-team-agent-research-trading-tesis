import numpy as np
import pandas as pd

PARAM_SPACE = {
    "trend_n": (50, 300, "int"),
    "look_n": (10, 60, "int"),
    "vol_n": (10, 60, "int"),
    "k": (0.75, 2.5, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, trend_n, look_n, vol_n, k, hold_max):
    close = df["close"]
    open_ = df["open"]

    trend_ma = close.rolling(trend_n).mean()

    roll_max = close.rolling(look_n).max()

    ret = close.pct_change()
    vol = ret.rolling(vol_n).std()

    drawdown = roll_max - close
    threshold = k * vol * close

    bar_up = (close > open_).astype(float)

    out = pd.DataFrame(index=df.index)
    out["trend_ma"] = trend_ma
    out["roll_max"] = roll_max
    out["vol"] = vol
    out["drawdown"] = drawdown
    out["threshold"] = threshold
    out["bar_up"] = bar_up
    return out


def generate_signals(df, trend_n, look_n, vol_n, k, hold_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, trend_n, look_n, vol_n, k, hold_max)

    trend_ma = ind["trend_ma"]
    roll_max = ind["roll_max"]
    drawdown = ind["drawdown"]
    threshold = ind["threshold"]

    long_trend_ok = close > trend_ma
    retrace_ok = drawdown >= threshold
    bar_confirm = close > open_

    entries = long_trend_ok & retrace_ok & bar_confirm
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_idx = -1
    entry_roll_max = np.nan

    close_vals = close.values
    trend_ma_vals = trend_ma.values
    roll_max_vals = roll_max.values
    entries_vals = entries.values

    for i in range(n):
        if in_pos:
            bars_held = i - entry_idx
            target_reached = (not np.isnan(entry_roll_max)) and close_vals[i] > entry_roll_max
            trend_broken = (not np.isnan(trend_ma_vals[i])) and close_vals[i] < trend_ma_vals[i]
            time_out = bars_held >= hold_max

            if target_reached or trend_broken or time_out:
                exits.iloc[i] = True
                in_pos = False
                entry_idx = -1
                entry_roll_max = np.nan
                continue

        if (not in_pos) and entries_vals[i]:
            in_pos = True
            entry_idx = i
            entry_roll_max = roll_max_vals[i]

    return entries, exits