import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_caida": (3, 16, "int"),
    "ventana_vol": (48, 400, "int"),
    "umbral_vol": (1.0, 3.5, "float"),
    "factor_vol": (1.1, 2.5, "float"),
    "hold_max": (6, 60, "int"),
}


def indicators(df, n_caida, ventana_vol, umbral_vol, factor_vol, hold_max):
    close = df["close"]
    volume = df["volume"]

    ret_1 = close.pct_change()
    ret_n = close / close.shift(n_caida) - 1

    vol_30 = ret_1.rolling(ventana_vol).std().shift(1)
    ret_n_shift = ret_n.shift(1)

    threshold_level = -umbral_vol * vol_30 * np.sqrt(n_caida)

    vol_avg_100 = volume.rolling(100).mean().shift(1)
    vol_last = volume.shift(1)
    vol_ratio = vol_last / vol_avg_100

    close_last = close.shift(1)
    low_last = df["low"].shift(1)

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n_shift
    out["vol_30"] = vol_30
    out["threshold_level"] = threshold_level
    out["vol_ratio"] = vol_ratio
    out["close_last"] = close_last
    out["low_last"] = low_last
    out["ref_close_n_back"] = close.shift(n_caida + 1)
    return out


def generate_signals(df, n_caida, ventana_vol, umbral_vol, factor_vol, hold_max):
    ind = indicators(df, n_caida, ventana_vol, umbral_vol, factor_vol, hold_max)

    cond_drop = ind["ret_n"] < ind["threshold_level"]
    cond_volume = ind["vol_ratio"] > factor_vol
    cond_absorbed = ind["close_last"] > ind["low_last"]

    valid = ind["ret_n"].notna() & ind["threshold_level"].notna() & ind["vol_ratio"].notna()

    entries = cond_drop & cond_volume & cond_absorbed & valid
    entries = entries.fillna(False)

    close = df["close"]
    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    ref_level_arr = ind["ref_close_n_back"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0
    recovery_level = np.nan

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if (not np.isnan(recovery_level) and close_arr[i] >= recovery_level) or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
                recovery_level = np.nan
            continue

        if entries_arr[i]:
            in_position = True
            bars_in_pos = 0
            recovery_level = ref_level_arr[i]

    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits