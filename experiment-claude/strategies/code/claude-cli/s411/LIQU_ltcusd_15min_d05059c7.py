import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_barras": (3, 16, "int"),
    "z_min": (1.0, 3.5, "float"),
    "act_max": (0.5, 1.3, "float"),
    "hold_ma": (12, 120, "int"),
    "hold_max": (6, 72, "int"),
}


def indicators(df, n_barras, z_min, act_max, hold_ma, hold_max):
    close = df["close"]
    volume = df["volume"]

    ret_1 = close.pct_change()
    ret_n = close / close.shift(n_barras) - 1
    vol_ref = ret_1.rolling(96).std()

    vol_mean_n = volume.rolling(n_barras).mean()
    vol_mean_day = volume.rolling(96).mean()
    act_ratio = vol_mean_n / vol_mean_day

    threshold = -z_min * vol_ref * math.sqrt(n_barras)

    is_weekend = pd.Series(df.index.dayofweek >= 5, index=df.index)

    ma_close = close.rolling(hold_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["vol_ref"] = vol_ref
    out["threshold"] = threshold
    out["act_ratio"] = act_ratio
    out["is_weekend"] = is_weekend
    out["ma_close"] = ma_close

    return out


def generate_signals(df, n_barras, z_min, act_max, hold_ma, hold_max):
    close = df["close"]
    ind = indicators(df, n_barras, z_min, act_max, hold_ma, hold_max)

    cond_weekend = ind["is_weekend"]
    cond_drop = ind["ret_n"] < ind["threshold"]
    cond_low_activity = ind["act_ratio"] < act_max

    valid = cond_weekend & cond_drop & cond_low_activity
    valid = valid.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    n = len(df)

    ma_close = ind["ma_close"].values
    close_vals = close.values
    valid_vals = valid.values

    for i in range(n):
        if not in_position:
            if valid_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            cond_a = (not np.isnan(ma_close[i])) and (close_vals[i] >= ma_close[i])
            cond_b = bars_held >= hold_max
            if cond_a or cond_b:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits