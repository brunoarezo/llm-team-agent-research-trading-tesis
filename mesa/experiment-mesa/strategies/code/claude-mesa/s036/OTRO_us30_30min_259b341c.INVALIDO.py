import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_n": (20, 120, "int"),
    "thr_open": (0.3, 2.0, "float"),
    "hold_max": (1, 5, "int"),
}


def indicators(df, atr_n, thr_open, hold_max):
    close = df["close"]
    open_ = df["open"]

    hour = df.index.hour
    minute = df.index.minute
    is1630 = pd.Series((hour == 16) & (minute == 30), index=df.index)

    # Rendimiento apertura-cierre de cada barra, pero solo tiene sentido
    # economico en las barras de 16:30 (primera barra de contado).
    r_open_all = np.log(close / open_)
    r_open = r_open_all.where(is1630)

    # Subserie formada SOLO por las barras de 16:30: su orden posicional
    # es el orden de jornadas, sin usar ninguna fecha.
    sub = r_open.dropna()
    sd_sub = sub.rolling(atr_n, min_periods=atr_n).std(ddof=1).shift(1)
    z_sub = sub / sd_sub

    sd_open = sd_sub.reindex(df.index)
    z_open = z_sub.reindex(df.index)

    out = pd.DataFrame(
        {
            "r_open": r_open,
            "sd_open": sd_open,
            "z_open": z_open,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, thr_open, hold_max):
    ind = indicators(df, atr_n, thr_open, hold_max)

    hour = df.index.hour
    minute = df.index.minute
    is1630 = pd.Series((hour == 16) & (minute == 30), index=df.index)
    is2130 = pd.Series((hour == 21) & (minute == 30), index=df.index)
    is2300 = pd.Series((hour == 23) & (minute == 0), index=df.index)

    # La barra situada 10 posiciones antes debe ser la de 16:30 de la
    # MISMA sesion (16:30 + 10 barras de 30min = 21:30, sin cruzar medianoche).
    prev10_is1630 = is1630.shift(10).fillna(False).astype(bool)

    z_entry = ind["z_open"].shift(10)
    sd_entry = ind["sd_open"].shift(10)
    open_1630_10before = df["open"].shift(10)

    sd_valid = sd_entry.notna() & (sd_entry != 0)

    cond_base = (
        is2130
        & prev10_is1630
        & sd_valid
        & (z_entry >= thr_open)
        & (df["close"] > open_1630_10before)
    )
    cond_base = cond_base.fillna(False).to_numpy()
    is2300_arr = is2300.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_since = i - entry_idx
            if bars_since >= hold_max or is2300_arr[i]:
                exits[i] = True
                in_position = False
                entry_idx = -1
            continue

        if cond_base[i]:
            entries[i] = True
            in_position = True
            entry_idx = i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits