import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_window": (20, 60, "int"),
    "lookback": (150, 500, "int"),
    "breakout_window": (10, 40, "int"),
    "stop_mult": (1.0, 3.5, "float"),
    "hold_max": (15, 80, "int"),
}


def indicators(df, vol_window, lookback, breakout_window, stop_mult, hold_max):
    close = df["close"]

    returns = close.pct_change()
    vol = returns.rolling(vol_window).std()

    vol_rank = vol.rolling(lookback).apply(
        lambda x: (x[-1] <= np.nanpercentile(x, 25)) if np.all(~np.isnan(x)) else np.nan,
        raw=True,
    )

    range_high = close.rolling(breakout_window).max()
    range_ma = close.rolling(breakout_window).mean()

    out = pd.DataFrame(index=df.index)
    out["returns"] = returns
    out["vol"] = vol
    out["is_compressed"] = vol_rank
    out["range_high"] = range_high
    out["range_ma"] = range_ma
    out["stop_mult"] = stop_mult
    out["hold_max"] = hold_max
    return out


def generate_signals(df, vol_window, lookback, breakout_window, stop_mult, hold_max):
    close = df["close"]
    ind = indicators(df, vol_window, lookback, breakout_window, stop_mult, hold_max)

    is_compressed = ind["is_compressed"].fillna(0).astype(bool)
    was_compressed = is_compressed.shift(1).fillna(False)

    prev_range_high = ind["range_high"].shift(1)

    entries = was_compressed & (close > prev_range_high)
    entries = entries.fillna(False)

    range_ma = ind["range_ma"]
    vol_at_entry = ind["vol"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_vol = np.nan
    bars_held = 0

    close_vals = close.values
    ma_vals = range_ma.values
    vol_vals = vol_at_entry.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_held += 1
            stop_level = entry_price - stop_mult * entry_vol * entry_price
            ma_val = ma_vals[i]
            cond_ma = (not math.isnan(ma_val)) and (close_vals[i] < ma_val)
            cond_stop = (not math.isnan(stop_level)) and (close_vals[i] < stop_level)
            cond_time = bars_held >= hold_max
            if cond_ma or cond_stop or cond_time:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_vol = np.nan
                bars_held = 0
        else:
            if entries_vals[i] and not (math.isnan(vol_vals[i]) if i < len(vol_vals) else True):
                in_position = True
                entry_price = close_vals[i]
                entry_vol = vol_vals[i]
                bars_held = 0

    return entries, exits