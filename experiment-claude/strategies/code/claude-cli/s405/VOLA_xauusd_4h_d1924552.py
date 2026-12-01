import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_compresion": (4, 20, "int"),
    "ventana_larga": (30, 100, "int"),
    "ratio_compresion": (0.4, 0.9, "float"),
    "ventana_salida": (3, 15, "int"),
    "hold_max": (8, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, ventana_compresion, ventana_larga, ratio_compresion, ventana_salida, hold_max):
    tr = _true_range(df)

    atr_corto = tr.rolling(ventana_compresion, min_periods=ventana_compresion).mean()
    atr_largo = tr.rolling(ventana_larga, min_periods=ventana_larga).mean()

    ratio = atr_corto / atr_largo

    compresion_activa = ratio < ratio_compresion

    max_compresion = df["close"].shift(1).rolling(
        ventana_compresion, min_periods=ventana_compresion
    ).max()

    min_salida = df["close"].shift(1).rolling(
        ventana_salida, min_periods=ventana_salida
    ).min()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_corto"] = atr_corto
    out["atr_largo"] = atr_largo
    out["ratio_compresion"] = ratio
    out["compresion_activa"] = compresion_activa.astype(float)
    out["max_compresion"] = max_compresion
    out["min_salida"] = min_salida

    return out


def generate_signals(df, ventana_compresion, ventana_larga, ratio_compresion, ventana_salida, hold_max):
    ind = indicators(
        df,
        ventana_compresion=ventana_compresion,
        ventana_larga=ventana_larga,
        ratio_compresion=ratio_compresion,
        ventana_salida=ventana_salida,
        hold_max=hold_max,
    )

    compresion_prev = ind["compresion_activa"].shift(1).fillna(0).astype(bool)
    ruptura = df["close"] > ind["max_compresion"]

    entradas_raw = (compresion_prev & ruptura).fillna(False)

    salida_rango = (df["close"] < ind["min_salida"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entradas_vals = entradas_raw.values
    salida_vals = salida_rango.values

    for i in range(n):
        if not en_posicion:
            if entradas_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if salida_vals[i] or barras_en_posicion >= hold_max:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entries, exits