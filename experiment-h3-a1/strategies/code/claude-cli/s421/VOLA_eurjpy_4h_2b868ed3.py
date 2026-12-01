import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corta": (3, 12, "int"),
    "n_larga": (40, 120, "int"),
    "ratio_expansion": (1.4, 2.5, "float"),
    "hold_max": (4, 24, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, n_corta, n_larga, ratio_expansion, hold_max):
    tr = _true_range(df)

    vol_corta = tr.rolling(window=n_corta, min_periods=n_corta).mean()
    vol_larga = tr.rolling(window=n_larga, min_periods=n_larga).mean()

    ratio_vol = vol_corta / vol_larga

    ret_acum = df["close"] / df["close"].shift(n_corta) - 1.0

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["vol_corta"] = vol_corta
    out["vol_larga"] = vol_larga
    out["ratio_vol"] = ratio_vol
    out["ret_acum"] = ret_acum

    return out


def generate_signals(df, n_corta, n_larga, ratio_expansion, hold_max):
    ind = indicators(df, n_corta, n_larga, ratio_expansion, hold_max)

    ratio_vol = ind["ratio_vol"]
    ret_acum = ind["ret_acum"]

    valid = ratio_vol.notna() & ret_acum.notna()

    entry_cond = valid & (ratio_vol > ratio_expansion) & (ret_acum < 0.0)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_cond_arr = entry_cond.to_numpy()
    ratio_vol_arr = ratio_vol.to_numpy()

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            vol_normalized = (not np.isnan(ratio_vol_arr[i])) and ratio_vol_arr[i] < 1.0
            time_exceeded = bars_in_pos >= hold_max
            if vol_normalized or time_exceeded:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entry_cond_arr[i]:
                entries[i] = True
                in_position = True
                bars_in_pos = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s