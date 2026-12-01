import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "ma_len": (10, 60, "int"),
    "hold_bars": (2, 12, "int"),
    "usar_filtro_ma": (0, 1, "int"),
}


def indicators(df, hora_entrada, ma_len, hold_bars, usar_filtro_ma):
    close = df["close"]
    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    dow = df.index.dayofweek
    hour = df.index.hour

    es_lunes_martes = pd.Series(np.isin(dow, [0, 1]), index=df.index)
    es_hora_entrada = pd.Series(hour == hora_entrada, index=df.index)

    close_prev = close.shift(1)
    ma_prev = ma.shift(1)
    filtro_ma = close_prev >= ma_prev

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["close_prev"] = close_prev
    out["ma_prev"] = ma_prev
    out["filtro_ma_ok"] = filtro_ma.astype(float)
    out["es_lunes_martes"] = es_lunes_martes.astype(float)
    out["es_hora_entrada"] = es_hora_entrada.astype(float)

    return out


def generate_signals(df, hora_entrada, ma_len, hold_bars, usar_filtro_ma):
    close = df["close"]
    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    dow = df.index.dayofweek
    hour = df.index.hour

    es_lunes_martes = np.isin(dow, [0, 1])
    es_hora_entrada = (hour == hora_entrada)

    close_prev = close.shift(1)
    ma_prev = ma.shift(1)
    filtro_ma = (close_prev >= ma_prev)

    condicion_base = pd.Series(es_lunes_martes & es_hora_entrada, index=df.index)

    if usar_filtro_ma == 1:
        entries = condicion_base & filtro_ma.fillna(False)
    else:
        entries = condicion_base

    entries = entries.fillna(False)

    n = len(df)
    entry_idx = np.where(entries.values)[0]
    exits = pd.Series(False, index=df.index)

    for idx in entry_idx:
        exit_pos = idx + hold_bars
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits