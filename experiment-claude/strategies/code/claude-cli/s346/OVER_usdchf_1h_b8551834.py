import pandas as pd
import numpy as np

PARAM_SPACE = {
    "act_len": (10, 60, "int"),
    "q_low": (0.3, 0.9, "float"),
    "trend_len": (10, 80, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, act_len, q_low, trend_len, hold_max):
    act = df["volume"]
    act_med = act.rolling(act_len, min_periods=act_len).median().shift(1)

    tr = df["high"] - df["low"]
    tr_med = tr.rolling(act_len, min_periods=act_len).median().shift(1)

    trend_ma = df["close"].rolling(trend_len, min_periods=trend_len).mean().shift(1)

    out = pd.DataFrame(index=df.index)
    out["act"] = act
    out["act_med"] = act_med
    out["act_ratio"] = act / act_med
    out["tr"] = tr
    out["tr_med"] = tr_med
    out["trend_ma"] = trend_ma
    out["close_vs_trend"] = df["close"] - trend_ma
    return out


def generate_signals(df, act_len, q_low, trend_len, hold_max):
    ind = indicators(df, act_len, q_low, trend_len, hold_max)

    act = ind["act"]
    act_med = ind["act_med"]
    tr = ind["tr"]
    tr_med = ind["tr_med"]
    close = df["close"]
    trend_ma = ind["trend_ma"]
    low = df["low"]

    valid = act_med.notna() & tr_med.notna() & trend_ma.notna()

    cond_low_act = act < (q_low * act_med)
    cond_low_range = tr < tr_med
    cond_trend_up = close > trend_ma

    raw_entry = valid & cond_low_act & cond_low_range & cond_trend_up

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entry_bar_low = np.nan

    act_vals = act.values
    act_med_vals = act_med.values
    close_vals = close.values
    low_vals = low.values
    raw_entry_vals = raw_entry.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
                entry_bar_low = low_vals[i]
        else:
            bars_held += 1
            act_recovered = (
                not np.isnan(act_med_vals[i]) and act_vals[i] > act_med_vals[i]
            )
            hold_exceeded = bars_held >= hold_max
            broke_down = close_vals[i] < entry_bar_low

            if act_recovered or hold_exceeded or broke_down:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                entry_bar_low = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits