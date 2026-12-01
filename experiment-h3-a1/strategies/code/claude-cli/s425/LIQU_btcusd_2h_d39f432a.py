import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_lookback": (20, 300, "int"),
    "range_mult": (1.0, 4.0, "float"),
    "activity_pctile": (10, 50, "int"),
    "hold_bars": (2, 20, "int"),
    "stop_mult": (1.0, 5.0, "float"),
}


def indicators(df, vol_lookback, range_mult, activity_pctile, hold_bars, stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    bar_range = (high - low)
    atr = bar_range.rolling(vol_lookback, min_periods=vol_lookback).mean()

    p_act = volume.rolling(vol_lookback, min_periods=vol_lookback).quantile(
        activity_pctile / 100.0
    )

    denom = bar_range.replace(0.0, np.nan)
    close_pos = (close - low) / denom

    mid_point = low + bar_range / 2.0
    lower_third = low + bar_range / 3.0

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["p_act"] = p_act
    out["volume"] = volume
    out["close_pos"] = close_pos
    out["mid_point"] = mid_point
    out["lower_third"] = lower_third
    return out


def generate_signals(df, vol_lookback, range_mult, activity_pctile, hold_bars, stop_mult):
    ind = indicators(df, vol_lookback, range_mult, activity_pctile, hold_bars, stop_mult)

    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    atr = ind["atr"]
    p_act = ind["p_act"]
    bar_range = ind["bar_range"]
    lower_third = ind["lower_third"]
    mid_point = ind["mid_point"]

    cond_range = bar_range > (range_mult * atr)
    cond_activity = volume < p_act
    cond_close_low = close < lower_third

    entry_signal = (cond_range & cond_activity & cond_close_low).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    target = np.nan
    stop_level = np.nan

    idx = df.index
    entry_arr = entry_signal.to_numpy()
    close_arr = close.to_numpy()
    mid_arr = mid_point.to_numpy()
    low_arr = low.to_numpy()
    atr_arr = atr.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
                target = mid_arr[i]
                stop_lvl = low_arr[i] - stop_mult * atr_arr[i]
                stop_level = stop_lvl
        else:
            bars_held += 1
            exit_now = False
            if not np.isnan(target) and close_arr[i] >= target:
                exit_now = True
            elif bars_held >= hold_bars:
                exit_now = True
            elif not np.isnan(stop_level) and close_arr[i] < stop_level:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False
                target = np.nan
                stop_level = np.nan

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)

    return entries, exits