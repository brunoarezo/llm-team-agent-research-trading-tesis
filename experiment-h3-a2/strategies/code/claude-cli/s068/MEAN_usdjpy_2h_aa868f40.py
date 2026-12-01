import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "k": (1.0, 3.0, "float"),
    "n_largo": (50, 200, "int"),
    "k_stop": (2.5, 5.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n, k, n_largo, k_stop, hold_max):
    close = df["close"]

    media = close.rolling(n).mean()
    sigma = close.rolling(n).std()
    banda_inferior = media - k * sigma
    banda_stop = media - k_stop * sigma
    media_larga = close.rolling(n_largo).mean()

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["sigma"] = sigma
    out["banda_inferior"] = banda_inferior
    out["banda_stop"] = banda_stop
    out["media_larga"] = media_larga
    out["dist_a_media"] = close - media
    return out


def generate_signals(df, n, k, n_largo, k_stop, hold_max):
    close = df["close"]

    media = close.rolling(n).mean()
    sigma = close.rolling(n).std()
    banda_inferior = media - k * sigma
    banda_stop = media - k_stop * sigma
    media_larga = close.rolling(n_largo).mean()

    banda_inferior_prev = banda_inferior.shift(1)
    close_prev = close.shift(1)

    cruce_bajista = (close < banda_inferior) & (close_prev >= banda_inferior_prev)
    filtro_tendencia = close > media_larga

    entries = cruce_bajista & filtro_tendencia
    entries = entries.fillna(False)

    salida_reversion = close >= media
    salida_stop = close < banda_stop

    n_rows = len(df)
    entries_arr = entries.to_numpy()
    salida_reversion_arr = salida_reversion.fillna(False).to_numpy()
    salida_stop_arr = salida_stop.fillna(False).to_numpy()

    exits_arr = np.zeros(n_rows, dtype=bool)
    in_position = False
    barras_en_pos = 0

    for i in range(n_rows):
        if in_position:
            barras_en_pos += 1
            if salida_reversion_arr[i] or salida_stop_arr[i] or barras_en_pos >= hold_max:
                exits_arr[i] = True
                in_position = False
                barras_en_pos = 0
        elif entries_arr[i]:
            in_position = True
            barras_en_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits