import pandas as pd
import numpy as np

PARAM_SPACE = {
    "v_frac": (0.3, 0.9, "float"),
    "buf_atr": (0.1, 0.6, "float"),
    "k": (4, 12, "int"),
}


def indicators(df, v_frac, buf_atr, k):
    k = int(k)

    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # B = bloque de k barras inmediatamente anteriores a t (excluye t)
    H = high.shift(1).rolling(k).max()
    # A = media de (high-low) de las ultimas 100 barras cerradas hasta t inclusive
    A = (high - low).rolling(100).mean()
    # Vk = mediana de volumen de las k barras de B
    Vk = volume.shift(1).rolling(k).median()
    # M120 = mediana de volumen de las 120 barras cerradas anteriores a t
    M120 = volume.shift(1).rolling(120).median()

    threshold = H + buf_atr * A
    vol_threshold = v_frac * M120

    out = pd.DataFrame(
        {
            "H": H,
            "A": A,
            "Vk": Vk,
            "M120": M120,
            "threshold": threshold,
            "vol_threshold": vol_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, v_frac, buf_atr, k):
    k = int(k)

    ind = indicators(df, v_frac, buf_atr, k)

    hour = df.index.hour
    hour_mask = pd.Series(np.isin(hour, [12, 16, 20]), index=df.index)

    raw_entry = (df["close"] > ind["threshold"]) & (ind["Vk"] < ind["vol_threshold"]) & hour_mask
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    hold_bars = min(2 * k, 12)

    H_vals = ind["H"].values
    close_vals = df["close"].values
    hour_vals = np.asarray(hour)
    raw_vals = raw_entry.values

    in_position = False
    entry_idx = -1
    entry_H = np.nan
    planned_exit_idx = -1

    for i in range(n):
        if not in_position:
            if raw_vals[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_H = H_vals[i]
                planned_exit_idx = min(i + hold_bars, n - 1)
        else:
            if i > entry_idx:
                invalidated = close_vals[i] < entry_H
                time_exit = i >= planned_exit_idx
                if invalidated or time_exit:
                    exit_i = i
                    # regla de medianoche: traslada la salida a la barra siguiente
                    if hour_vals[exit_i] == 0 and exit_i + 1 < n:
                        exit_i = exit_i + 1
                    if exit_i < n:
                        exits[exit_i] = True
                    in_position = False
                    entry_idx = -1
                    entry_H = np.nan
                    planned_exit_idx = -1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s