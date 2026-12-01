import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_n": (4, 20, "int"),
    "vol_n": (20, 80, "int"),
    "z_entrada": (1.0, 4.0, "float"),
    "ma_n": (5, 40, "int"),
    "hold_max": (4, 48, "int"),
}


def indicators(df, ret_n, vol_n, z_entrada, ma_n, hold_max):
    close = df["close"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))

    ret_acum = np.log(close / close.shift(ret_n))
    vol = log_ret.rolling(vol_n).std()
    ma = close.rolling(ma_n).mean()

    z_score = ret_acum / vol
    bounce = close > low

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["ret_acum"] = ret_acum
    out["vol"] = vol
    out["z_score"] = z_score
    out["ma"] = ma
    out["bounce"] = bounce
    return out


def generate_signals(df, ret_n, vol_n, z_entrada, ma_n, hold_max):
    ind = indicators(df, ret_n, vol_n, z_entrada, ma_n, hold_max)
    close = df["close"]

    ret_acum_prev = ind["ret_acum"].shift(1)
    vol_prev = ind["vol"].shift(1)
    z_prev = ret_acum_prev / vol_prev

    entries = (z_prev < -z_entrada) & ind["bounce"]
    entries = entries.fillna(False)

    exit_ma = close > ind["ma"]

    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    exit_ma_arr = exit_ma.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if exit_ma_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits