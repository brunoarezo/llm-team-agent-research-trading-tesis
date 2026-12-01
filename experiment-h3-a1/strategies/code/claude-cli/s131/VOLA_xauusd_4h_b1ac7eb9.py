import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_corta": (5, 20, "int"),
    "n_larga": (30, 100, "int"),
    "ratio_compresion": (0.3, 0.9, "float"),
    "max_barras": (5, 40, "int"),
}


def indicators(df, n_corta, n_larga, ratio_compresion, max_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # Rango verdadero (true range) de cada barra cerrada
    tr = np.maximum(
        high - low,
        np.maximum((high - prev_close).abs(), (low - prev_close).abs()),
    )

    # Rango medio verdadero corto y largo, medidos SOLO con barras
    # anteriores a la actual (shift(1) excluye la barra en curso)
    atr_corta = tr.rolling(n_corta).mean().shift(1)
    atr_larga = tr.rolling(n_larga).mean().shift(1)

    # Cociente de compresion: adimensional, no depende de un umbral en precio
    compresion = atr_corta / atr_larga

    # Maximo y minimo de las n_corta barras ANTERIORES (excluyen la actual)
    max_previo = high.rolling(n_corta).max().shift(1)
    min_previo = low.rolling(n_corta).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr_corta"] = atr_corta
    out["atr_larga"] = atr_larga
    out["compresion"] = compresion
    out["max_previo"] = max_previo
    out["min_previo"] = min_previo
    return out


def generate_signals(df, n_corta, n_larga, ratio_compresion, max_barras):
    ind = indicators(df, n_corta, n_larga, ratio_compresion, max_barras)
    close = df["close"]

    rango_comprimido = ind["compresion"] < ratio_compresion
    ruptura_alcista = close > ind["max_previo"]
    condicion_entrada = (rango_comprimido & ruptura_alcista).fillna(False)

    condicion_salida_rango = (close < ind["min_previo"]).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entrada_vals = condicion_entrada.to_numpy()
    salida_vals = condicion_salida_rango.to_numpy()

    for i in range(len(df)):
        if not en_posicion:
            if entrada_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if salida_vals[i] or barras_en_posicion >= max_barras:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entries, exits