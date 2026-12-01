import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "mult_rango": (1.5, 4.0, "float"),
    "tercio": (0.2, 0.45, "float"),
    "hold_barras": (2, 20, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, atr_n, mult_rango, tercio, hold_barras, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    rango_verdadero = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = rango_verdadero.rolling(window=atr_n, min_periods=atr_n).mean()

    rango_barra = (high - low).replace(0, np.nan)
    posicion_cierre = (close - low) / rango_barra

    es_capitulacion = (rango_verdadero > mult_rango * atr) & (posicion_cierre <= tercio)

    out = pd.DataFrame(index=df.index)
    out["rango_verdadero"] = rango_verdadero
    out["atr"] = atr
    out["posicion_cierre"] = posicion_cierre
    out["es_capitulacion"] = es_capitulacion.astype(bool)
    out["stop_nivel"] = close - stop_atr * atr
    return out


def generate_signals(df, atr_n, mult_rango, tercio, hold_barras, stop_atr):
    ind = indicators(df, atr_n, mult_rango, tercio, hold_barras, stop_atr)
    n = len(df)

    es_capitulacion = ind["es_capitulacion"].to_numpy()
    atr = ind["atr"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()

    entradas = np.zeros(n, dtype=bool)
    salidas = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0
    precio_entrada = np.nan
    stop_precio = np.nan

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            stop_alcanzado = low[i] <= stop_precio
            tiempo_agotado = barras_en_posicion >= hold_barras
            if stop_alcanzado or tiempo_agotado:
                salidas[i] = True
                en_posicion = False
                barras_en_posicion = 0
                precio_entrada = np.nan
                stop_precio = np.nan
            continue

        if i > 0 and es_capitulacion[i - 1] and not np.isnan(atr[i - 1]):
            entradas[i] = True
            en_posicion = True
            barras_en_posicion = 0
            precio_entrada = close[i]
            stop_precio = precio_entrada - stop_atr * atr[i - 1]

    entradas = pd.Series(entradas, index=df.index, dtype=bool)
    salidas = pd.Series(salidas, index=df.index, dtype=bool)
    return entradas, salidas