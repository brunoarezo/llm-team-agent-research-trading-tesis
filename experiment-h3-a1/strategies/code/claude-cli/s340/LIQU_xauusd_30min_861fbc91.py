import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_apertura": (12, 15, "int"),
    "mult_rango": (1.1, 2.5, "float"),
    "rango_lookback": (10, 60, "int"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, hora_apertura, mult_rango, rango_lookback, hold_bars):
    rango = df["high"] - df["low"]
    mediana_rango = rango.rolling(rango_lookback, min_periods=rango_lookback).median()
    retorno_barra = df["close"] - df["open"]

    es_hora_apertura = df.index.hour == hora_apertura

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["mediana_rango"] = mediana_rango
    out["retorno_barra"] = retorno_barra
    out["ratio_rango"] = rango / mediana_rango
    out["es_hora_apertura"] = es_hora_apertura.astype(int)
    return out


def generate_signals(df, hora_apertura, mult_rango, rango_lookback, hold_bars):
    ind = indicators(df, hora_apertura, mult_rango, rango_lookback, hold_bars)

    condicion_apertura = ind["es_hora_apertura"].astype(bool)
    retorno_negativo = ind["retorno_barra"] < 0
    rafaga_actividad = ind["ratio_rango"] > mult_rango

    entries = condicion_apertura & retorno_negativo & rafaga_actividad
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    high_barra_b = df["high"]

    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        nivel_recuperacion = high_barra_b.iloc[i]
        salida_tiempo = min(i + hold_bars, n - 1)

        salida_asignada = salida_tiempo
        for j in range(i + 1, salida_tiempo + 1):
            if df["close"].iloc[j] >= nivel_recuperacion:
                salida_asignada = j
                break

        exits.iloc[salida_asignada] = True

    return entries, exits