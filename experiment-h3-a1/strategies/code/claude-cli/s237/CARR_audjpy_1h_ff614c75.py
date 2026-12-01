import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (10, 100, "int"),
    "hora_entrada": (18, 23, "int"),
    "hora_salida": (2, 8, "int"),
}


def indicators(df, n_tendencia, hora_entrada, hora_salida):
    sma_tendencia = df["close"].rolling(window=n_tendencia, min_periods=n_tendencia).mean()
    hora = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["hora"] = hora
    out["tendencia_alcista"] = df["close"] > sma_tendencia
    out["es_hora_entrada"] = hora == hora_entrada
    out["es_hora_salida"] = hora == hora_salida
    return out


def generate_signals(df, n_tendencia, hora_entrada, hora_salida):
    ind = indicators(df, n_tendencia, hora_entrada, hora_salida)

    entries = ind["es_hora_entrada"] & ind["tendencia_alcista"]
    exits = ind["es_hora_salida"] | (~ind["tendencia_alcista"])

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits