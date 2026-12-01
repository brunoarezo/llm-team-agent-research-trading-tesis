import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (5, 10, "int"),
    "ventana_asia_bars": (4, 12, "int"),
    "tendencia_n": (10, 60, "int"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, hora_entrada, ventana_asia_bars, tendencia_n, hold_bars):
    close = df["close"]
    hora_entrada = int(hora_entrada)
    ventana_asia_bars = int(ventana_asia_bars)
    tendencia_n = int(tendencia_n)

    es_hora_entrada = pd.Series(
        (df.index.hour == hora_entrada).astype(int), index=df.index
    )

    cierre_ultima_asia = close.shift(1)
    cierre_previo_ventana = close.shift(1 + ventana_asia_bars)
    retorno_asia = cierre_ultima_asia / cierre_previo_ventana - 1.0

    sma_tendencia = close.rolling(window=tendencia_n, min_periods=tendencia_n).mean()
    dist_sma = close - sma_tendencia

    out = pd.DataFrame(index=df.index)
    out["es_hora_entrada"] = es_hora_entrada
    out["retorno_asia"] = retorno_asia
    out["sma_tendencia"] = sma_tendencia
    out["dist_sma"] = dist_sma
    return out


def generate_signals(df, hora_entrada, ventana_asia_bars, tendencia_n, hold_bars):
    ind = indicators(df, hora_entrada, ventana_asia_bars, tendencia_n, hold_bars)
    close = df["close"]
    low = df["low"]

    condicion_entrada = (
        (ind["es_hora_entrada"] == 1)
        & (ind["retorno_asia"] > 0)
        & (close > ind["sma_tendencia"])
    )
    condicion_entrada = condicion_entrada.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    cond_arr = condicion_entrada.to_numpy()
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    hold_bars_int = int(hold_bars)

    en_posicion = False
    barras_en_posicion = 0
    low_entrada = -np.inf

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salir = False
            if close_arr[i] < low_entrada:
                salir = True
            elif barras_en_posicion >= hold_bars_int:
                salir = True
            if salir:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0
                low_entrada = -np.inf
            continue

        if cond_arr[i]:
            entries[i] = True
            en_posicion = True
            barras_en_posicion = 0
            low_entrada = low_arr[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s