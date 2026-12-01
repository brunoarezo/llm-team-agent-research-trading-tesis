import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_exp": (1.2, 3.0, "float"),
    "n_atr": (5, 30, "int"),
    "n_tendencia": (20, 100, "int"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, k_exp, n_atr, n_tendencia, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low
    rango_medio = rango.rolling(n_atr).mean()
    ratio_expansion = rango / rango_medio

    cierre_anterior = close.shift(1)
    es_bajista = (close < cierre_anterior).astype(float)

    rango_seguro = rango.replace(0, np.nan)
    posicion_cierre = (close - low) / rango_seguro
    posicion_cierre = posicion_cierre.fillna(0.0)

    media_tendencia = close.rolling(n_tendencia).mean()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_medio"] = rango_medio
    out["ratio_expansion"] = ratio_expansion
    out["es_bajista"] = es_bajista
    out["posicion_cierre"] = posicion_cierre
    out["media_tendencia"] = media_tendencia
    out["high_barra"] = high
    return out


def generate_signals(df, k_exp, n_atr, n_tendencia, hold_max):
    ind = indicators(df, k_exp, n_atr, n_tendencia, hold_max)
    close = df["close"]

    condicion_expansion = ind["ratio_expansion"] > k_exp
    condicion_bajista = ind["es_bajista"] > 0.5
    condicion_recuperacion = ind["posicion_cierre"] > 0.5
    condicion_tendencia = close > ind["media_tendencia"]

    entradas = (
        condicion_expansion
        & condicion_bajista
        & condicion_recuperacion
        & condicion_tendencia
    ).fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barra_entrada_idx = -1
    high_objetivo = np.nan

    entradas_arr = entradas.to_numpy()
    high_arr = df["high"].to_numpy()
    close_arr = close.to_numpy()

    for i in range(n):
        if en_posicion:
            barras_transcurridas = i - barra_entrada_idx
            tp_alcanzado = close_arr[i] > high_objetivo
            tiempo_agotado = barras_transcurridas >= hold_max
            if tp_alcanzado or tiempo_agotado:
                salidas.iloc[i] = True
                en_posicion = False
                barra_entrada_idx = -1
                high_objetivo = np.nan
                continue

        if (not en_posicion) and entradas_arr[i]:
            en_posicion = True
            barra_entrada_idx = i
            high_objetivo = high_arr[i]

    return entradas, salidas