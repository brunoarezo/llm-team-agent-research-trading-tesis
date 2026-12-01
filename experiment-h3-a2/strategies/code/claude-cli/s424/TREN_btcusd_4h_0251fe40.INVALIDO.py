import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_barras": (15, 150, "int"),
    "ventana_persistencia": (8, 50, "int"),
    "frac_minima": (0.5, 0.9, "float"),
    "frac_salida": (0.2, 0.55, "float"),
    "salida_min_barras": (8, 25, "int"),
}


def indicators(df, ma_barras, ventana_persistencia, frac_minima, frac_salida, salida_min_barras):
    close = df["close"]

    ma = close.rolling(ma_barras).mean()
    por_encima = (close > ma).astype(float)
    frac_encima = por_encima.rolling(ventana_persistencia).mean()
    ma_pasada = ma.shift(ventana_persistencia)
    pendiente_positiva = (ma > ma_pasada).astype(float)
    minimo_salida = close.rolling(salida_min_barras).min()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["frac_encima"] = frac_encima
    out["ma_pasada"] = ma_pasada
    out["pendiente_positiva"] = pendiente_positiva
    out["minimo_salida"] = minimo_salida
    out["frac_minima_umbral"] = frac_minima
    out["frac_salida_umbral"] = frac_salida
    return out


def generate_signals(df, ma_barras, ventana_persistencia, frac_minima, frac_salida, salida_min_barras):
    close = df["close"]

    ma = close.rolling(ma_barras).mean()
    por_encima = (close > ma).astype(float)
    frac_encima = por_encima.rolling(ventana_persistencia).mean()
    ma_pasada = ma.shift(ventana_persistencia)
    minimo_salida = close.rolling(salida_min_barras).min()

    entries = (
        (frac_encima >= frac_minima)
        & (close > ma)
        & (ma > ma_pasada)
    ).fillna(False)

    exits = (
        (frac_encima < frac_salida)
        | (close < minimo_salida)
    ).fillna(False)

    return entries, exits