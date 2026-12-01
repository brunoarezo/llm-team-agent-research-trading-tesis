import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ventana": (6, 20, "int"),
    "umbral_entrada": (0.62, 0.80, "float"),
    "umbral_salida": (0.30, 0.50, "float"),
    "hold_max": (6, 20, "int"),
}

_HORAS_SESION = (16, 18, 20)


def _subserie_mask(df):
    return df.index.hour.isin(_HORAS_SESION)


def indicators(df, n_ventana, umbral_entrada, umbral_salida, hold_max):
    mask = _subserie_mask(df)
    n = len(df)

    b_full = pd.Series(np.nan, index=df.index)
    cuota_full = pd.Series(np.nan, index=df.index)

    if mask.any():
        sub_idx = df.index[mask]
        close_sub = df.loc[mask, "close"]
        open_sub = df.loc[mask, "open"]

        b = (close_sub.values > open_sub.values).astype(float)
        b_series = pd.Series(b, index=sub_idx)

        cuota = b_series.rolling(window=n_ventana, min_periods=n_ventana).mean()

        b_full.loc[sub_idx] = b_series.values
        cuota_full.loc[sub_idx] = cuota.values

    out = pd.DataFrame(index=df.index)
    out["es_sesion"] = mask.astype(int)
    out["b"] = b_full
    out["cuota"] = cuota_full
    out["umbral_entrada"] = umbral_entrada
    out["umbral_salida"] = umbral_salida
    out["hold_max"] = hold_max
    return out


def generate_signals(df, n_ventana, umbral_entrada, umbral_salida, hold_max):
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    mask = _subserie_mask(df)
    if not mask.any():
        return entries, exits

    sub_idx = df.index[mask]
    close_sub = df.loc[mask, "close"].values
    open_sub = df.loc[mask, "open"].values
    m = len(sub_idx)

    b = (close_sub > open_sub).astype(float)

    cuota = np.full(m, np.nan)
    if m >= n_ventana:
        csum = np.cumsum(b)
        cuota[n_ventana - 1:] = (
            csum[n_ventana - 1:] - np.concatenate(([0.0], csum[:-n_ventana]))
        ) / n_ventana

    entries_sub = np.zeros(m, dtype=bool)
    exits_sub = np.zeros(m, dtype=bool)

    posicion_abierta = False
    entrada_pos = -1

    for i in range(m):
        if not posicion_abierta:
            if not np.isnan(cuota[i]) and cuota[i] >= umbral_entrada:
                entries_sub[i] = True
                posicion_abierta = True
                entrada_pos = i
        else:
            j = i
            tenencia = j - entrada_pos
            salida_por_umbral = (
                j > entrada_pos
                and not np.isnan(cuota[j])
                and cuota[j] <= umbral_salida
            )
            salida_por_tope = tenencia >= hold_max
            if salida_por_umbral or salida_por_tope:
                exits_sub[i] = True
                posicion_abierta = False
                entrada_pos = -1

    entries.loc[sub_idx] = entries_sub
    exits.loc[sub_idx] = exits_sub

    return entries, exits