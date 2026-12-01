import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_stats": (10, 60, "int"),
    "z_umbral": (1.0, 4.0, "float"),
    "mult_tics": (1.2, 4.0, "float"),
    "n_salida": (5, 40, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_stats, z_umbral, mult_tics, n_salida, hold_max):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()

    ret_mean = ret.rolling(n_stats).mean().shift(1)
    ret_std = ret.rolling(n_stats).std().shift(1)
    vol_mean = volume.rolling(n_stats).mean().shift(1)

    z_score = (ret - ret_mean) / ret_std
    vol_ratio = volume / vol_mean

    ema_salida = close.ewm(span=n_salida, adjust=False).mean()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_mean"] = ret_mean
    out["ret_std"] = ret_std
    out["z_score"] = z_score
    out["vol_mean"] = vol_mean
    out["vol_ratio"] = vol_ratio
    out["ema_salida"] = ema_salida
    return out


def generate_signals(df, n_stats, z_umbral, mult_tics, n_salida, hold_max):
    ind = indicators(df, n_stats, z_umbral, mult_tics, n_salida, hold_max)
    close = df["close"]

    entries = (ind["z_score"] < -z_umbral) & (ind["vol_ratio"] > mult_tics)
    entries = entries.fillna(False)

    above_ema = close >= ind["ema_salida"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entries_arr = entries.to_numpy()
    above_ema_arr = above_ema.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if above_ema_arr[i] or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits