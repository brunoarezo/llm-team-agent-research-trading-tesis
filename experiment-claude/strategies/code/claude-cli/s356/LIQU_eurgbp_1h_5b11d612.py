import pandas as pd
import numpy as np

PARAM_SPACE = {
    "move_mult": (1.0, 3.0, "float"),
    "vol_len": (10, 60, "int"),
    "tick_pct": (0.3, 0.9, "float"),
    "vol_ma": (10, 60, "int"),
    "rev_ma": (3, 30, "int"),
}


def indicators(df, move_mult, vol_len, tick_pct, vol_ma, rev_ma):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()
    ret_std = ret.rolling(vol_len).std()

    vol_avg = volume.rolling(vol_ma).mean()

    rev_level = close.rolling(rev_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["move_threshold"] = move_mult * ret_std
    out["vol_avg"] = vol_avg
    out["tick_threshold"] = tick_pct * vol_avg
    out["rev_level"] = rev_level
    return out


def generate_signals(df, move_mult, vol_len, tick_pct, vol_ma, rev_ma):
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, move_mult, vol_len, tick_pct, vol_ma, rev_ma)

    extreme_down_move = ind["ret"] < -ind["move_threshold"]
    low_tick_activity = volume < ind["tick_threshold"]

    entries = (extreme_down_move & low_tick_activity).fillna(False)

    recovered = close >= ind["rev_level"]
    recovered = recovered.fillna(False)

    hold_max = int(round((vol_len + vol_ma + rev_ma) / 3))
    hold_max = max(hold_max, rev_ma)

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
            if recovered_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                continue
        if entries_arr[i] and not in_position:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits