import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_barras": (2, 8, "int"),
    "k": (0.8, 3.0, "float"),
    "hold_bars": (2, 12, "int"),
    "ventanas_viernes": (3, 8, "int"),
    "vol_lookback": (50, 150, "int"),
}


def _session_return(df, ret_barras):
    return df["close"] / df["close"].shift(ret_barras) - 1.0


def indicators(df, ret_barras, k, hold_bars, ventanas_viernes, vol_lookback):
    idx = df.index
    weekday = pd.Series(idx.dayofweek, index=idx)

    ret = _session_return(df, ret_barras)
    vol = ret.rolling(vol_lookback, min_periods=vol_lookback).std()
    threshold = -k * vol
    zscore = ret / vol.replace(0.0, np.nan)

    bars_per_day = 6
    bar_of_day = pd.Series(np.arange(len(idx)), index=idx) % bars_per_day
    bars_from_fri_close = (4 - weekday) * bars_per_day + (bars_per_day - 1 - bar_of_day)
    bars_from_fri_close = bars_from_fri_close.where(weekday <= 4, np.nan)

    is_late_window = (weekday == 4) & (bars_from_fri_close < ventanas_viernes)
    is_late_thu = (weekday == 3) & (bars_from_fri_close < ventanas_viernes) & (ret < threshold * 1.5)
    in_window = is_late_window | is_late_thu

    pre_drop_close = df["close"].shift(ret_barras)

    out = pd.DataFrame(index=idx)
    out["ret"] = ret
    out["vol"] = vol
    out["threshold"] = threshold
    out["zscore"] = zscore
    out["in_window"] = in_window.astype(float)
    out["pre_drop_close"] = pre_drop_close
    return out


def generate_signals(df, ret_barras, k, hold_bars, ventanas_viernes, vol_lookback):
    ind = indicators(df, ret_barras, k, hold_bars, ventanas_viernes, vol_lookback)

    valid = ind["vol"].notna() & ind["pre_drop_close"].notna()
    raw_entry = (
        valid
        & (ind["in_window"] > 0)
        & (ind["ret"] < ind["threshold"])
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    close = df["close"].values
    pre_drop = ind["pre_drop_close"].values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_bar = -1
    entry_pre_drop_close = np.nan

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_bar
            recovered = close[i] > entry_pre_drop_close
            if bars_held >= hold_bars or recovered:
                exits_arr[i] = True
                in_position = False
        else:
            if raw_entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                entry_bar = i
                entry_pre_drop_close = pre_drop[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits