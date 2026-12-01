import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_banda": (20, 80, "int"),
    "k_entrada": (1.0, 3.0, "float"),
    "mult_rango": (0.8, 2.0, "float"),
    "n_confirmacion": (2, 8, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_banda, k_entrada, mult_rango, n_confirmacion, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    media = close.rolling(n_banda, min_periods=n_banda).mean()
    desviacion = close.rolling(n_banda, min_periods=n_banda).std()
    banda_inferior = media - k_entrada * desviacion

    rango_verdadero = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    rango_corto = rango_verdadero.rolling(5, min_periods=5).mean()
    rango_largo = rango_verdadero.rolling(n_banda, min_periods=n_banda).mean()
    ratio_rango = rango_corto / rango_largo

    minimo_confirmacion = low.rolling(n_confirmacion, min_periods=n_confirmacion).min()

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desviacion"] = desviacion
    out["banda_inferior"] = banda_inferior
    out["rango_corto"] = rango_corto
    out["rango_largo"] = rango_largo
    out["ratio_rango"] = ratio_rango
    out["minimo_confirmacion"] = minimo_confirmacion
    return out


def generate_signals(df, n_banda, k_entrada, mult_rango, n_confirmacion, hold_max):
    close = df["close"]
    ind = indicators(df, n_banda, k_entrada, mult_rango, n_confirmacion, hold_max)

    media_prev = ind["media"].shift(1)
    banda_inferior_prev = ind["banda_inferior"].shift(1)
    ratio_rango_prev = ind["ratio_rango"].shift(1)
    minimo_confirmacion_prev = ind["minimo_confirmacion"].shift(1)
    close_prev = close.shift(1)

    condicion_desviacion = close_prev < banda_inferior_prev
    condicion_sin_expansion = ratio_rango_prev <= mult_rango
    condicion_estabilizacion = close_prev > minimo_confirmacion_prev

    entradas = (
        condicion_desviacion
        & condicion_sin_expansion
        & condicion_estabilizacion
    ).fillna(False)

    salida_reversion = (close_prev > media_prev).fillna(False)

    barras_en_posicion = pd.Series(0, index=df.index, dtype=int)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    contador = 0
    for i in range(len(df)):
        if en_posicion:
            contador += 1
            if salida_reversion.iloc[i] or contador >= hold_max:
                salidas.iloc[i] = True
                en_posicion = False
                contador = 0

        if not en_posicion and entradas.iloc[i]:
            en_posicion = True
            contador = 0

    return entradas, salidas