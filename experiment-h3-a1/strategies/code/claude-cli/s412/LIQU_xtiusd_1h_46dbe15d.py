import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_down": (3, 6, "int"),
    "k_sigma": (1.0, 3.0, "float"),
    "vol_mult": (1.0, 2.5, "float"),
    "hold_bars": (2, 10, "int"),
}


def indicators(df, n_down, k_sigma, vol_mult, hold_bars):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    ret1 = close.pct_change()
    sigma100 = ret1.rolling(100, min_periods=100).std()

    cum_ret_down = close.pct_change(n_down)

    is_down_bar = (close < open_).astype(int)
    down_streak = is_down_bar.rolling(n_down, min_periods=n_down).sum()
    all_down = (down_streak == n_down)

    vol_median50 = volume.rolling(50, min_periods=50).median()
    vol_ratio = volume / vol_median50

    high_of_streak = df["high"].rolling(n_down, min_periods=n_down).max()

    out = pd.DataFrame(index=df.index)
    out["ret1"] = ret1
    out["sigma100"] = sigma100
    out["cum_ret_down"] = cum_ret_down
    out["all_down"] = all_down
    out["vol_ratio"] = vol_ratio
    out["high_of_streak"] = high_of_streak
    out["threshold"] = -k_sigma * sigma100
    return out


def generate_signals(df, n_down, k_sigma, vol_mult, hold_bars):
    ind = indicators(df, n_down, k_sigma, vol_mult, hold_bars)

    cond_down_streak = ind["all_down"].fillna(False)
    cond_extension = ind["cum_ret_down"] < ind["threshold"]
    cond_vol = ind["vol_ratio"] > vol_mult

    raw_entry = (cond_down_streak & cond_extension & cond_vol).fillna(False)

    # Use only fully materialized prior bar: shift by 1 to avoid lookahead
    entry_signal = raw_entry.shift(1).fillna(False).astype(bool)

    high_of_streak_prev = ind["high_of_streak"].shift(1)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    streak_high = np.nan

    close_vals = df["close"].values
    entry_vals = entry_signal.values
    streak_high_vals = high_of_streak_prev.values

    for i in range(n):
        if in_position:
            bars_held += 1
            close_above = (not math.isnan(streak_high)) and (close_vals[i] > streak_high)
            if close_above or bars_held >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                streak_high = np.nan
                continue

        if not in_position and entry_vals[i]:
            entries.iloc[i] = True
            in_position = True
            bars_held = 0
            streak_high = streak_high_vals[i]

    return entries, exits