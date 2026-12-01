import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_corto": (3, 12, "int"),
    "atr_largo": (15, 60, "int"),
    "umbral_comp": (0.4, 0.9, "float"),
    "n_tendencia": (30, 150, "int"),
    "hold_max": (5, 40, "int"),
}


def _atr(df, periodo):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(periodo).mean()


def indicators(df, atr_corto, atr_largo, umbral_comp, n_tendencia, hold_max):
    atr_c = _atr(df, atr_corto)
    atr_l = _atr(df, atr_largo)
    ratio = atr_c / atr_l
    media_tendencia = df["close"].rolling(n_tendencia).mean()

    out = pd.DataFrame(index=df.index)
    out["atr_corto"] = atr_c
    out["atr_largo"] = atr_l
    out["ratio"] = ratio
    out["media_tendencia"] = media_tendencia
    out["compresion"] = ratio < umbral_comp
    out["por_encima_media"] = df["close"] > media_tendencia
    return out


def generate_signals(df, atr_corto, atr_largo, umbral_comp, n_tendencia, hold_max):
    ind = indicators(df, atr_corto, atr_largo, umbral_comp, n_tendencia, hold_max)

    ratio = ind["ratio"]
    compresion = ind["compresion"]
    por_encima_media = ind["por_encima_media"]

    entradas_raw = (compresion & por_encima_media).fillna(False)

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    ratio_vals = ratio.values
    entradas_raw_vals = entradas_raw.values

    for i in range(n):
        if not en_posicion:
            if entradas_raw_vals[i]:
                entradas.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            r = ratio_vals[i]
            ratio_normalizado = (not np.isnan(r)) and (r > 1.0)
            tiempo_agotado = barras_en_posicion >= hold_max
            if ratio_normalizado or tiempo_agotado:
                salidas.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entradas, salidas