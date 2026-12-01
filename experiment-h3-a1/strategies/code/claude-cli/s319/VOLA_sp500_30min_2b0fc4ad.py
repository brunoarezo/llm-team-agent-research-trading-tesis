import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "k": (1.0, 3.0, "float"),
    "n_largo": (50, 200, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n, k, n_largo, hold_max):
    close = df["close"]

    media_corta = close.rolling(window=n, min_periods=n).mean()
    desviacion = close.rolling(window=n, min_periods=n).std()
    banda_inferior = media_corta - k * desviacion
    media_larga = close.rolling(window=n_largo, min_periods=n_largo).mean()

    out = pd.DataFrame(index=df.index)
    out["media_corta"] = media_corta
    out["desviacion"] = desviacion
    out["banda_inferior"] = banda_inferior
    out["media_larga"] = media_larga
    return out


def generate_signals(df, n, k, n_largo, hold_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, n, k, n_largo, hold_max)
    media_corta = ind["media_corta"]
    banda_inferior = ind["banda_inferior"]
    media_larga = ind["media_larga"]

    barra_bajista = close < open_
    tendencia_alcista = close > media_larga

    entries = (
        (close < banda_inferior)
        & barra_bajista
        & tendencia_alcista
        & media_corta.notna()
        & media_larga.notna()
    )

    vuelve_a_media = close > media_corta

    n_rows = len(df)
    entries_arr = entries.to_numpy()
    vuelve_arr = vuelve_a_media.to_numpy()

    exits_arr = np.zeros(n_rows, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n_rows):
        if in_position:
            bars_in_position += 1
            if vuelve_arr[i] or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_position = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits