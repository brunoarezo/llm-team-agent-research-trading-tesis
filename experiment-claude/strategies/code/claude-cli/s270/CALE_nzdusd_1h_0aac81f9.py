import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "hora_entrada": (0, 23, "int"),
    "hold_bars": (4, 72, "int"),
    "filtro_n": (10, 100, "int"),
}


def indicators(df, dia_entrada, hora_entrada, hold_bars, filtro_n):
    ma = df["close"].rolling(window=filtro_n, min_periods=filtro_n).mean()

    idx = df.index
    if hasattr(idx, "dayofweek"):
        dow = pd.Series(idx.dayofweek, index=idx)
        hour = pd.Series(idx.hour, index=idx)
    else:
        dow = pd.Series(0, index=idx)
        hour = pd.Series(0, index=idx)

    is_slot = (dow == dia_entrada) & (hour == hora_entrada)

    out = pd.DataFrame(index=df.index)
    out["ma_filtro"] = ma
    out["dow"] = dow
    out["hour"] = hour
    out["es_tramo_entrada"] = is_slot.astype(float)
    out["estructura_intacta"] = (df["close"] > ma).astype(float)
    return out


def generate_signals(df, dia_entrada, hora_entrada, hold_bars, filtro_n):
    close = df["close"]
    ma = close.rolling(window=filtro_n, min_periods=filtro_n).mean()

    idx = df.index
    if hasattr(idx, "dayofweek"):
        dow = idx.dayofweek
        hour = idx.hour
    else:
        dow = np.zeros(len(idx), dtype=int)
        hour = np.zeros(len(idx), dtype=int)

    dow = pd.Series(dow, index=idx)
    hour = pd.Series(hour, index=idx)

    is_slot = (dow == dia_entrada) & (hour == hora_entrada)
    estructura_ok = close > ma

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    slot_ok = (is_slot & estructura_ok).to_numpy()

    en_posicion = False
    barras_restantes = 0

    for i in range(n):
        if en_posicion:
            barras_restantes -= 1
            if barras_restantes <= 0:
                exits.iloc[i] = True
                en_posicion = False
            continue

        if slot_ok[i]:
            entries.iloc[i] = True
            en_posicion = True
            barras_restantes = hold_bars

    return entries, exits