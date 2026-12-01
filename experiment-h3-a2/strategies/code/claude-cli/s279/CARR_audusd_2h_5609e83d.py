import pandas as pd
import numpy as np

PARAM_SPACE = {
    "r_corto": (3, 15, "int"),
    "r_largo": (20, 80, "int"),
    "contraccion_umbral": (0.4, 0.9, "float"),
    "min_n": (5, 40, "int"),
    "expansion_salida": (0.1, 0.8, "float"),
}


def indicators(df, r_corto, r_largo, contraccion_umbral, min_n, expansion_salida):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    true_range = high - low
    rango_actual = true_range.rolling(r_corto).mean()
    rango_largo = true_range.rolling(r_largo).mean()

    ratio = rango_actual / rango_largo

    # mínimo de las min_n barras previas, sin incluir la barra actual
    min_previo = low.shift(1).rolling(min_n).min()

    out = pd.DataFrame(index=df.index)
    out["rango_actual"] = rango_actual
    out["rango_largo"] = rango_largo
    out["ratio_rango"] = ratio
    out["min_previo"] = min_previo
    out["close"] = close
    return out


def generate_signals(df, r_corto, r_largo, contraccion_umbral, min_n, expansion_salida):
    ind = indicators(df, r_corto, r_largo, contraccion_umbral, min_n, expansion_salida)

    ratio = ind["ratio_rango"]
    min_previo = ind["min_previo"]
    close = ind["close"]

    contraccion_activa = ratio < contraccion_umbral
    no_liquidacion = close > min_previo

    entries = (contraccion_activa & no_liquidacion).fillna(False)

    expansion_terminada = ratio > (1 + expansion_salida)
    exits = expansion_terminada.fillna(False)

    return entries, exits