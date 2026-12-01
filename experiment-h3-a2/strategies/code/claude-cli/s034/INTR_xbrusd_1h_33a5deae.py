import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ini": (11, 15, "int"),
    "n_ventana": (2, 6, "int"),
    "n_prev": (2, 8, "int"),
    "umbral_ret": (0.2, 2.0, "float"),
    "vol_lookback": (50, 150, "int"),
}


def indicators(df, hora_ini, n_ventana, n_prev, umbral_ret, vol_lookback):
    close = df["close"]
    ret = close.pct_change()

    ret_prev_sum = ret.rolling(n_prev).sum().shift(1)
    vol_std = ret.rolling(vol_lookback).std()

    hours = df.index.hour
    hora_fin = (hora_ini + n_ventana) % 24
    if hora_fin > hora_ini:
        en_ventana = (hours >= hora_ini) & (hours < hora_fin)
    else:
        en_ventana = (hours >= hora_ini) | (hours < hora_fin)
    en_ventana = pd.Series(en_ventana, index=df.index)

    umbral_dinamico = umbral_ret * vol_std

    out = pd.DataFrame(index=df.index)
    out["ret_prev_sum"] = ret_prev_sum
    out["vol_std"] = vol_std
    out["umbral_dinamico"] = umbral_dinamico
    out["en_ventana"] = en_ventana.astype(float)
    return out


def generate_signals(df, hora_ini, n_ventana, n_prev, umbral_ret, vol_lookback):
    ind = indicators(df, hora_ini, n_ventana, n_prev, umbral_ret, vol_lookback)

    condicion_impulso = ind["ret_prev_sum"] > ind["umbral_dinamico"]
    en_ventana_bool = ind["en_ventana"] > 0.5

    inicio_ventana = en_ventana_bool & (~en_ventana_bool.shift(1).fillna(False))

    entries = en_ventana_bool & condicion_impulso & inicio_ventana
    entries = entries.fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)

    low = df["low"].to_numpy()
    close_arr = df["close"].to_numpy()

    for idx in entry_idx:
        salida_tiempo = idx + n_ventana
        stop_barra_min = low[idx]
        salida_idx = None
        limite = min(salida_tiempo, n - 1)
        for j in range(idx + 1, limite + 1):
            if close_arr[j] < stop_barra_min:
                salida_idx = j
                break
        if salida_idx is None:
            salida_idx = min(salida_tiempo, n - 1)
        exits.iloc[salida_idx] = True

    entries = entries & (~exits)

    return entries, exits