import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "act_len": (3, 15, "int"),
    "act_ratio": (0.35, 0.9, "float"),
    "drop_bars": (2, 12, "int"),
    "drop_pct": (0.005, 0.03, "float"),
    "hold_bars": (4, 24, "int"),
}


def indicators(df, act_len, act_ratio, drop_bars, drop_pct, hold_bars):
    volume = df["volume"]

    act = volume.rolling(act_len, min_periods=act_len).mean()
    act_ref = volume.rolling(10 * act_len, min_periods=10 * act_len).mean()
    act_ratio_series = act / act_ref

    cum_ret = df["close"].pct_change(drop_bars)

    out = pd.DataFrame(index=df.index)
    out["act"] = act
    out["act_ref"] = act_ref
    out["act_ratio"] = act_ratio_series
    out["cum_ret"] = cum_ret
    return out


def generate_signals(df, act_len, act_ratio, drop_bars, drop_pct, hold_bars):
    ind = indicators(df, act_len, act_ratio, drop_bars, drop_pct, hold_bars)

    contraction = ind["act_ratio"] <= act_ratio
    drop = ind["cum_ret"] <= -drop_pct

    entries = (contraction & drop).fillna(False)

    recovered = (ind["act_ratio"] >= 1.0).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    recovered_arr = recovered.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if recovered_arr[i] or bars_held >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits