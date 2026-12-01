import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_apertura_asia": (21, 23, "int"),
    "hora_londres": (6, 9, "int"),
    "n_impulso": (2, 8, "int"),
    "n_atr": (8, 30, "int"),
    "k_desliz": (0.3, 2.5, "float"),
    "hold_max": (6, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, hora_apertura_asia, hora_londres, n_impulso, n_atr, k_desliz, hold_max):
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    atr_rel = atr / close

    ret_impulso = (close / close.shift(n_impulso)) - 1.0

    umbral_venta = -k_desliz * atr_rel

    hora = df.index.hour
    es_apertura_asia = pd.Series(hora == hora_apertura_asia, index=df.index)
    es_apertura_londres = pd.Series(hora == hora_londres, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr_rel"] = atr_rel
    out["ret_impulso"] = ret_impulso
    out["umbral_venta"] = umbral_venta
    out["es_apertura_asia"] = es_apertura_asia.astype(float)
    out["es_apertura_londres"] = es_apertura_londres.astype(float)
    out["venta_forzada"] = (ret_impulso < umbral_venta).astype(float)

    return out


def generate_signals(df, hora_apertura_asia, hora_londres, n_impulso, n_atr, k_desliz, hold_max):
    ind = indicators(df, hora_apertura_asia, hora_londres, n_impulso, n_atr, k_desliz, hold_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    es_apertura_asia = ind["es_apertura_asia"].astype(bool)
    es_apertura_londres = ind["es_apertura_londres"].astype(bool)
    venta_forzada = ind["venta_forzada"].astype(bool)

    condicion_entrada = es_apertura_asia & venta_forzada
    condicion_entrada = condicion_entrada.fillna(False)

    en_posicion = False
    barras_en_posicion = 0

    idx = df.index

    for i in range(n):
        if not en_posicion:
            if condicion_entrada.iloc[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salida_por_londres = bool(es_apertura_londres.iloc[i])
            salida_por_tiempo = barras_en_posicion >= hold_max
            if salida_por_londres or salida_por_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entries, exits