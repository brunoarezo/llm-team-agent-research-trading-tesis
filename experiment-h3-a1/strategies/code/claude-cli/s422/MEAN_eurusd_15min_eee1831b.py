import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_media": (20, 120, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "hold_max": (5, 40, "int"),
    "z_stop": (3.0, 6.0, "float"),
}


def indicators(df, n_media, z_entrada, z_salida, hold_max, z_stop):
    close = df["close"]

    sma = close.rolling(n_media).mean()
    std = close.rolling(n_media).std()
    z = (close - sma) / std.replace(0, np.nan)

    ret = close.pct_change()
    vol20 = ret.rolling(20).std()
    vol_rank = vol20.rolling(500).rank(pct=True)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["z"] = z
    out["vol20"] = vol20
    out["vol_rank"] = vol_rank
    return out


def generate_signals(df, n_media, z_entrada, z_salida, hold_max, z_stop):
    ind = indicators(df, n_media, z_entrada, z_salida, hold_max, z_stop)
    z = ind["z"]
    vol_rank = ind["vol_rank"]

    not_high_vol = vol_rank < 0.9

    raw_entry = (z <= -z_entrada) & not_high_vol & z.notna() & vol_rank.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    bars_in_pos = 0

    z_vals = z.to_numpy()
    entry_vals = raw_entry.to_numpy()
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        if in_pos:
            bars_in_pos += 1
            zi_valid = not np.isnan(zi)
            should_exit = False
            if zi_valid and zi >= -z_salida:
                should_exit = True
            elif bars_in_pos >= hold_max:
                should_exit = True
            elif zi_valid and zi <= -z_stop:
                should_exit = True
            if should_exit:
                exits_arr[i] = True
                in_pos = False
                bars_in_pos = 0
        else:
            if entry_vals[i]:
                entries_arr[i] = True
                in_pos = True
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits