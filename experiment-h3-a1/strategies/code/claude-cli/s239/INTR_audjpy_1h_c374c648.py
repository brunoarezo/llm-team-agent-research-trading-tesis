import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_fixing": (10, 14, "int"),
    "n_barras": (2, 8, "int"),
    "k": (0.5, 3.0, "float"),
    "atr_periodo": (5, 30, "int"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, hora_fixing, n_barras, k, atr_periodo, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_periodo, min_periods=atr_periodo).mean()

    ret_ventana = close / close.shift(n_barras) - 1.0

    es_hora_fixing = df.index.hour == hora_fixing

    umbral_bajista = -k * (atr / close.shift(n_barras))

    close_previo_tramo = close.shift(n_barras)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_ventana"] = ret_ventana
    out["umbral_bajista"] = umbral_bajista
    out["es_hora_fixing"] = es_hora_fixing.astype(int)
    out["close_previo_tramo"] = close_previo_tramo
    return out


def generate_signals(df, hora_fixing, n_barras, k, atr_periodo, hold_bars):
    ind = indicators(df, hora_fixing, n_barras, k, atr_periodo, hold_bars)
    close = df["close"]

    condicion_fixing = ind["es_hora_fixing"] == 1
    desplazamiento_anomalo = ind["ret_ventana"] < ind["umbral_bajista"]

    entradas_raw = condicion_fixing & desplazamiento_anomalo
    entradas_raw = entradas_raw.fillna(False)

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    nivel_recuperacion = np.nan

    entradas_arr = entradas_raw.values
    close_arr = close.values
    nivel_previo_arr = ind["close_previo_tramo"].values

    entradas_out = np.zeros(n, dtype=bool)
    salidas_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if entradas_arr[i]:
                entradas_out[i] = True
                en_posicion = True
                barras_en_posicion = 0
                nivel_recuperacion = nivel_previo_arr[i]
        else:
            barras_en_posicion += 1
            recupero_nivel = (
                not np.isnan(nivel_recuperacion) and close_arr[i] >= nivel_recuperacion
            )
            cumplio_horizonte = barras_en_posicion >= hold_bars
            if recupero_nivel or cumplio_horizonte:
                salidas_out[i] = True
                en_posicion = False
                barras_en_posicion = 0
                nivel_recuperacion = np.nan

    entradas = pd.Series(entradas_out, index=df.index)
    salidas = pd.Series(salidas_out, index=df.index)

    return entradas, salidas