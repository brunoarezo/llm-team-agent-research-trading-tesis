import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "expansion_mult": (1.5, 3.5, "float"),
    "close_quartile": (0.15, 0.45, "float"),
    "max_hold_bars": (4, 20, "int"),
    "stop_atr_mult": (0.1, 1.0, "float"),
}


def indicators(df, atr_period, expansion_mult, close_quartile, max_hold_bars, stop_atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    is_bearish = close < open_
    is_expansion = (tr > expansion_mult * atr) & is_bearish & (close_pos_in_range <= close_quartile)

    expansion_low = low.where(is_expansion)
    expansion_high = high.where(is_expansion)
    expansion_mid = ((expansion_high + expansion_low) / 2.0)

    # Carry forward the most recent expansion bar's levels for reference on later bars
    last_expansion_low = expansion_low.ffill()
    last_expansion_mid = expansion_mid.ffill()
    stop_level = last_expansion_low - stop_atr_mult * atr

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["close_pos_in_range"] = close_pos_in_range
    out["is_expansion_bar"] = is_expansion.astype(float)
    out["expansion_low"] = expansion_low
    out["expansion_mid"] = expansion_mid
    out["last_expansion_low"] = last_expansion_low
    out["last_expansion_mid"] = last_expansion_mid
    out["stop_level"] = stop_level

    return out


def generate_signals(df, atr_period, expansion_mult, close_quartile, max_hold_bars, stop_atr_mult):
    ind = indicators(df, atr_period, expansion_mult, close_quartile, max_hold_bars, stop_atr_mult)

    close = df["close"]
    low = df["low"]

    is_expansion = ind["is_expansion_bar"] == 1.0
    expansion_low_prev = ind["expansion_low"].shift(1)  # expansion bar's low, known from the bar right after it
    confirmation_ok = ~(low < expansion_low_prev)

    # Entry: previous bar was an expansion bar AND current bar did not make a new low below it
    entries = is_expansion.shift(1).fillna(False) & confirmation_ok
    entries = entries.fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    exp_mid_arr = ind["last_expansion_mid"].to_numpy()
    stop_arr = ind["stop_level"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    active_mid = np.nan
    active_stop = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = (not np.isnan(active_mid)) and (close_arr[i] > active_mid)
            hit_stop = (not np.isnan(active_stop)) and (close_arr[i] < active_stop)
            hit_time = bars_held >= max_hold_bars

            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                active_mid = np.nan
                active_stop = np.nan

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            active_mid = exp_mid_arr[i]
            active_stop = stop_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits