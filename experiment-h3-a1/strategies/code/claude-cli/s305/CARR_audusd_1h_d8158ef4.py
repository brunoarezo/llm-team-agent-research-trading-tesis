import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (100, 400, "int"),
    "vol_n": (10, 40, "int"),
    "vol_pct": (0.20, 0.60, "float"),
    "vol_pct_exit": (0.75, 0.98, "float"),
    "hold_max": (20, 200, "int"),
}


def indicators(df, ma_long, vol_n, vol_pct, vol_pct_exit, hold_max):
    close = df["close"]

    ma = close.rolling(window=ma_long, min_periods=ma_long).mean()

    ret = close.pct_change()
    vol = ret.rolling(window=vol_n, min_periods=vol_n).std()

    vol_rank = vol.rolling(window=500, min_periods=max(vol_n, 50)).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    above_ma = close > ma

    out = pd.DataFrame(index=df.index)
    out["ma_long"] = ma
    out["vol"] = vol
    out["vol_rank"] = vol_rank
    out["above_ma"] = above_ma.astype(float)
    return out


def generate_signals(df, ma_long, vol_n, vol_pct, vol_pct_exit, hold_max):
    close = df["close"]

    ma = close.rolling(window=ma_long, min_periods=ma_long).mean()

    ret = close.pct_change()
    vol = ret.rolling(window=vol_n, min_periods=vol_n).std()

    vol_rank = vol.rolling(window=500, min_periods=max(vol_n, 50)).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    above_ma = close > ma
    calm = vol_rank < vol_pct

    condition = above_ma & calm
    condition = condition.fillna(False)

    prev_condition = condition.shift(1).fillna(False)

    entries = condition & (~prev_condition)

    below_ma = close < ma
    panic = vol_rank > vol_pct_exit

    exit_condition = (below_ma | panic).fillna(False)

    entries = entries.fillna(False)

    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entry_idx = -1

    entries_arr = entries.to_numpy()
    exit_cond_arr = exit_condition.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if exit_cond_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0
            entry_idx = i

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits