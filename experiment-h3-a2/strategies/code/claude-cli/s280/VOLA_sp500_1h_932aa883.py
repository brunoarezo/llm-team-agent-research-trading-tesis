import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "umbral_rango": (1.3, 3.5, "float"),
    "tercio_umbral": (0.15, 0.5, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, atr_n, umbral_rango, tercio_umbral, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_prev = tr.shift(1).rolling(window=atr_n, min_periods=atr_n).mean()

    rango_ratio = tr / atr_prev

    rango_barra = (high - low).replace(0, np.nan)
    pos_cierre = (close - low) / rango_barra

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_prev"] = atr_prev
    out["rango_ratio"] = rango_ratio
    out["pos_cierre"] = pos_cierre
    return out


def generate_signals(df, atr_n, umbral_rango, tercio_umbral, hold_max):
    ind = indicators(df, atr_n, umbral_rango, tercio_umbral, hold_max)

    rango_ratio = ind["rango_ratio"]
    pos_cierre = ind["pos_cierre"]

    condicion_expansion = rango_ratio > umbral_rango
    condicion_cierre_debil = pos_cierre <= tercio_umbral

    entries = (condicion_expansion & condicion_cierre_debil).fillna(False)

    high = df["high"]
    close = df["close"]

    n = len(df)
    entries_arr = entries.to_numpy()
    high_arr = high.to_numpy()
    close_arr = close.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0
    high_entrada = np.nan

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if close_arr[i] > high_entrada or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                high_entrada = np.nan

        if (not en_posicion) and entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0
            high_entrada = high_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits