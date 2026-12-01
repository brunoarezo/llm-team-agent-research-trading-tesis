import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 30, "int"),
    "vol_mult": (1.2, 3.0, "float"),
    "exit_lookback": (5, 30, "int"),
    "hold_max": (5, 60, "int"),
    "ma_period": (100, 300, "int"),
}


def indicators(df, lookback, vol_mult, exit_lookback, hold_max, ma_period):
    low = df["low"]
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    prior_min_low = low.shift(1).rolling(window=lookback, min_periods=lookback).min()
    avg_volume = volume.rolling(window=20, min_periods=20).mean()
    vol_ratio = volume / avg_volume
    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range
    ma = close.rolling(window=ma_period, min_periods=ma_period).mean()
    prior_max_close = close.shift(1).rolling(window=exit_lookback, min_periods=exit_lookback).max()

    out = pd.DataFrame(index=df.index)
    out["prior_min_low"] = prior_min_low
    out["avg_volume"] = avg_volume
    out["vol_ratio"] = vol_ratio
    out["close_position"] = close_position
    out["ma"] = ma
    out["prior_max_close"] = prior_max_close
    return out


def generate_signals(df, lookback, vol_mult, exit_lookback, hold_max, ma_period):
    ind = indicators(df, lookback, vol_mult, exit_lookback, hold_max, ma_period)
    close = df["close"]
    low = df["low"]
    high = df["high"]

    sweep = low < ind["prior_min_low"]
    vol_expansion = ind["vol_ratio"] > vol_mult
    upper_third_close = close > (low + 0.66 * (high - low))
    uptrend = close > ind["ma"]

    raw_signal = sweep & vol_expansion & upper_third_close & uptrend
    raw_signal = raw_signal.fillna(False)

    entries = raw_signal.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    target_level = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    prior_max_close_arr = ind["prior_max_close"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = close_arr[i] > target_level if not np.isnan(target_level) else False
            hit_stop = close_arr[i] < entry_low
            hit_time = bars_held >= hold_max

            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_low = low_arr[i]
            target_level = prior_max_close_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits