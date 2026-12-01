import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_min": (10, 40, "int"),
    "mult_vol": (1.2, 3.0, "float"),
    "n_tendencia": (30, 120, "int"),
    "hold_max": (5, 30, "int"),
}


def indicators(df, n_min, mult_vol, n_tendencia, hold_max):
    close = df["close"]
    volume = df["volume"]

    rolling_min = close.rolling(n_min).min()
    is_min_of_n = (close <= rolling_min).astype(float)

    vol_media = volume.rolling(n_min).mean()
    vol_ratio = volume / vol_media

    sma_tendencia = close.rolling(n_tendencia).mean()
    sma_salida = close.rolling(n_min).mean()

    out = pd.DataFrame(index=df.index)
    out["rolling_min"] = rolling_min
    out["is_min_of_n"] = is_min_of_n
    out["vol_media"] = vol_media
    out["vol_ratio"] = vol_ratio
    out["sma_tendencia"] = sma_tendencia
    out["sma_salida"] = sma_salida
    return out


def generate_signals(df, n_min, mult_vol, n_tendencia, hold_max):
    close = df["close"]
    ind = indicators(df, n_min, mult_vol, n_tendencia, hold_max)

    cierre_es_minimo = close <= ind["rolling_min"]
    expansion_actividad = ind["vol_ratio"] > mult_vol
    sobre_tendencia = close > ind["sma_tendencia"]

    entries_raw = (cierre_es_minimo & expansion_actividad & sobre_tendencia).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entries_raw_arr = entries_raw.to_numpy()
    sma_salida_arr = ind["sma_salida"].to_numpy()
    close_arr = close.to_numpy()

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if not en_posicion:
            if entries_raw_arr[i]:
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            supera_sma = (
                not np.isnan(sma_salida_arr[i]) and close_arr[i] > sma_salida_arr[i]
            )
            if supera_sma or barras_en_posicion >= hold_max:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits