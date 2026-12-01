import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (15, 20, "int"),
    "hora_apertura": (6, 10, "int"),
    "n_tend": (10, 60, "int"),
    "hold_max": (10, 30, "int"),
}


def indicators(df, hora_cierre, hora_apertura, n_tend, hold_max):
    sma_tend = df["close"].rolling(window=n_tend, min_periods=n_tend).mean()
    dist_sma = df["close"] - sma_tend

    out = pd.DataFrame(index=df.index)
    out["sma_tend"] = sma_tend
    out["dist_sma"] = dist_sma
    out["hora"] = df.index.hour
    return out


def generate_signals(df, hora_cierre, hora_apertura, n_tend, hold_max):
    ind = indicators(df, hora_cierre, hora_apertura, n_tend, hold_max)

    hora = ind["hora"]
    es_barra_cierre = hora == hora_cierre
    es_barra_apertura = hora == hora_apertura

    filtro_tendencia = df["close"] > ind["sma_tend"]

    entries = es_barra_cierre & filtro_tendencia
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    apertura_arr = es_barra_apertura.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if apertura_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits