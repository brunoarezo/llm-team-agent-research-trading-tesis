import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_mediana": (30, 100, "int"),
    "k_umbral": (1.5, 3.0, "float"),
    "pos_cierre_min": (0.30, 0.60, "float"),
    "sma_periodo": (60, 150, "int"),
    "hold_max": (5, 25, "int"),
}


def indicators(df, n_mediana, k_umbral, pos_cierre_min, sma_periodo, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low
    rango_rel = rango / close

    mediana_rango = rango_rel.rolling(window=n_mediana, min_periods=n_mediana).median()

    rango_seguro = rango.replace(0, np.nan)
    pos_cierre = (close - low) / rango_seguro

    sma = close.rolling(window=sma_periodo, min_periods=sma_periodo).mean()

    out = pd.DataFrame(index=df.index)
    out["rango_rel"] = rango_rel
    out["mediana_rango"] = mediana_rango
    out["pos_cierre"] = pos_cierre
    out["sma"] = sma
    out["umbral_rango"] = k_umbral * mediana_rango
    return out


def generate_signals(df, n_mediana, k_umbral, pos_cierre_min, sma_periodo, hold_max):
    ind = indicators(df, n_mediana, k_umbral, pos_cierre_min, sma_periodo, hold_max)

    close = df["close"]

    rango_rel = ind["rango_rel"]
    mediana_rango = ind["mediana_rango"]
    pos_cierre = ind["pos_cierre"]
    sma = ind["sma"]

    barra_extrema = rango_rel > (k_umbral * mediana_rango)
    cierre_mitad_superior = pos_cierre > pos_cierre_min
    estructura_ok = close > sma

    condicion_entrada_barra = barra_extrema & cierre_mitad_superior & estructura_ok
    condicion_entrada_barra = condicion_entrada_barra.fillna(False)

    # La señal se evalúa sobre la barra ya cerrada; la entrada efectiva
    # ocurre en la siguiente barra (apertura siguiente), así que desplazamos
    # la condición un paso hacia adelante en el tiempo (shift(1), nunca shift negativo).
    entries = condicion_entrada_barra.shift(1).fillna(False).astype(bool)

    rango_normalizado = (rango_rel < mediana_rango).fillna(False)
    salida_normalizacion = rango_normalizado.shift(1).fillna(False).astype(bool)

    n = len(df)
    entries_arr = entries.to_numpy()
    salida_norm_arr = salida_normalizacion.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if salida_norm_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
            # si se abre una nueva entrada mientras ya se está en posición,
            # se ignora (no se puede duplicar tamaño con señales booleanas)
        else:
            if entries_arr[i]:
                en_posicion = True
                barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits