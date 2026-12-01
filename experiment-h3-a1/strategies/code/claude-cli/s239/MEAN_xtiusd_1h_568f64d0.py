import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_seq": (2, 6, "int"),
    "mult_vol": (1.2, 3.0, "float"),
    "n_vol": (5, 30, "int"),
    "pos_cierre": (0.05, 0.35, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n_seq, mult_vol, n_vol, pos_cierre, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    down_bar = close < close.shift(1)
    down_bar = down_bar.fillna(False)

    seq_count = down_bar.rolling(n_seq).sum()
    seq_down = (seq_count == n_seq)

    vol_media = volume.shift(1).rolling(n_vol).mean()
    vol_ratio = volume / vol_media

    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango

    out = pd.DataFrame(index=df.index)
    out["down_bar"] = down_bar
    out["seq_down"] = seq_down
    out["vol_media"] = vol_media
    out["vol_ratio"] = vol_ratio
    out["pos_en_rango"] = pos_en_rango

    return out


def generate_signals(df, n_seq, mult_vol, n_vol, pos_cierre, hold_max):
    ind = indicators(df, n_seq, mult_vol, n_vol, pos_cierre, hold_max)

    cond_secuencia = ind["seq_down"]
    cond_volumen = ind["vol_ratio"] > mult_vol
    cond_posicion = ind["pos_en_rango"] < pos_cierre

    entries = (cond_secuencia & cond_volumen & cond_posicion).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    high = df["high"]
    close = df["close"]

    in_position = False
    entry_idx = -1
    entry_high = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    high_arr = high.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if close_arr[i] > entry_high or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_high = high_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits