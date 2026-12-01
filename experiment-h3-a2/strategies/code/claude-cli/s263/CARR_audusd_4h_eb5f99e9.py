import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (7, 40, "int"),
    "mult_atr": (0.6, 2.5, "float"),
    "hold_bars": (6, 60, "int"),
    "stop_atr": (1.5, 5.0, "float"),
    "min_n": (5, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, atr_n, mult_atr, hold_bars, stop_atr, min_n):
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    prev_tr = tr.shift(1)
    prev_atr = atr.shift(1)
    prev_tr_ratio = prev_tr / prev_atr

    tr_ratio = tr / atr

    rolling_min = df["low"].rolling(min_n, min_periods=min_n).min().shift(1)
    above_min = df["close"] - rolling_min

    is_week_start = _week_start_flag(df)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["prev_tr_ratio"] = prev_tr_ratio
    out["tr_ratio"] = tr_ratio
    out["rolling_min"] = rolling_min
    out["above_min"] = above_min
    out["is_week_start"] = is_week_start.astype(float)
    return out


def _week_start_flag(df):
    idx = pd.DatetimeIndex(df.index)
    iso_week = idx.isocalendar().week.values
    iso_year = idx.isocalendar().year.values
    week_id = iso_year.astype(np.int64) * 100 + iso_week.astype(np.int64)
    week_series = pd.Series(week_id, index=df.index)
    is_new_week = week_series.ne(week_series.shift(1))
    is_new_week.iloc[0] = True
    return is_new_week


def generate_signals(df, atr_n, mult_atr, hold_bars, stop_atr, min_n):
    ind = indicators(df, atr_n, mult_atr, hold_bars, stop_atr, min_n)

    no_shock_prev_bar = ind["prev_tr_ratio"] < mult_atr
    above_recent_low = df["close"] > ind["rolling_min"]

    entries = ind["is_week_start"].astype(bool) & no_shock_prev_bar & above_recent_low
    entries = entries.fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    tr_ratio_arr = ind["tr_ratio"].to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    for i in range(n):
        if in_position:
            bars_held += 1
            disarm = (not np.isnan(tr_ratio_arr[i])) and (tr_ratio_arr[i] > stop_atr)
            if bars_held >= hold_bars or disarm:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if entries_arr[i] and not in_position:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)
    entries = entries & (~exits)

    return entries, exits