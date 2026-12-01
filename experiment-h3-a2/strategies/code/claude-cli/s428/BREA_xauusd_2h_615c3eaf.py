import pandas as pd
import numpy as np

PARAM_SPACE = {
    "breakout_lookback": (10, 80, "int"),
    "vol_mult": (1.1, 3.0, "float"),
    "vol_window": (15, 100, "int"),
    "trail_lookback": (5, 40, "int"),
    "max_hold": (10, 80, "int"),
}


def indicators(df, breakout_lookback, vol_mult, vol_window, trail_lookback, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    donchian_upper = high.shift(1).rolling(breakout_lookback).max()
    donchian_lower_trail = low.shift(1).rolling(trail_lookback).min()

    median_vol = volume.shift(1).rolling(vol_window).median()
    vol_ratio = volume / median_vol

    rng = (high - low).replace(0, np.nan)
    close_strength = (close - low) / rng

    out = pd.DataFrame(index=df.index)
    out["donchian_upper"] = donchian_upper
    out["donchian_lower_trail"] = donchian_lower_trail
    out["median_vol"] = median_vol
    out["vol_ratio"] = vol_ratio
    out["close_strength"] = close_strength
    return out


def generate_signals(df, breakout_lookback, vol_mult, vol_window, trail_lookback, max_hold):
    ind = indicators(df, breakout_lookback, vol_mult, vol_window, trail_lookback, max_hold)
    close = df["close"]

    breakout_cond = close > ind["donchian_upper"]
    volume_cond = ind["vol_ratio"] > vol_mult
    strength_cond = ind["close_strength"] > 0.5

    entries_raw = breakout_cond & volume_cond & strength_cond
    entries_raw = entries_raw.fillna(False)

    exit_trail_raw = close < ind["donchian_lower_trail"]
    exit_trail_raw = exit_trail_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_vals = entries_raw.values
    exit_trail_vals = exit_trail_raw.values

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exit_trail_vals[i] or bars_in_trade >= max_hold:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits