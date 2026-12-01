import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_mediana": (10, 60, "int"),
    "k_rango": (1.3, 3.5, "float"),
    "m_media": (10, 60, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n_mediana, k_rango, m_media, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango_true = high - low
    mediana_rango = rango_true.rolling(n_mediana, min_periods=n_mediana).median()

    rango_prev = rango_true.shift(1)
    mediana_prev = mediana_rango.shift(1)
    high_prev = high.shift(1)
    low_prev = low.shift(1)
    close_prev = close.shift(1)

    rango_prev_safe = rango_prev.replace(0, np.nan)
    posicion_cierre_prev = (close_prev - low_prev) / rango_prev_safe

    sma_m = close.rolling(m_media, min_periods=m_media).mean()

    barra_extrema_prev = (rango_prev > k_rango * mediana_prev).astype(float)
    cierre_debil_prev = (posicion_cierre_prev < 0.33).astype(float)
    cierre_bajo_media = (close < sma_m).astype(float)

    out = pd.DataFrame(index=df.index)
    out["rango_true"] = rango_true
    out["mediana_rango"] = mediana_rango
    out["rango_prev"] = rango_prev
    out["posicion_cierre_prev"] = posicion_cierre_prev
    out["sma_m"] = sma_m
    out["barra_extrema_prev"] = barra_extrema_prev
    out["cierre_debil_prev"] = cierre_debil_prev
    out["cierre_bajo_media"] = cierre_bajo_media
    out["hold_max"] = hold_max
    return out


def generate_signals(df, n_mediana, k_rango, m_media, hold_max):
    ind = indicators(df, n_mediana, k_rango, m_media, hold_max)

    condicion_entrada = (
        (ind["barra_extrema_prev"] == 1.0)
        & (ind["cierre_debil_prev"] == 1.0)
        & (ind["cierre_bajo_media"] == 1.0)
    )

    valido = (
        ind["mediana_rango"].notna()
        & ind["rango_prev"].notna()
        & ind["posicion_cierre_prev"].notna()
        & ind["sma_m"].notna()
    )

    entries = (condicion_entrada & valido).fillna(False)

    close = df["close"]
    sma_m = ind["sma_m"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    sma_arr = sma_m.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            reversion_completada = (
                not math.isnan(sma_arr[i]) and close_arr[i] > sma_arr[i]
            )
            tiempo_agotado = barras_en_posicion >= hold_max
            if reversion_completada or tiempo_agotado:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                continue

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits