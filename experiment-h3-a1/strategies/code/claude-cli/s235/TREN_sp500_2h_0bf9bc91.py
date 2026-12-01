import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (30, 120, "int"),
    "n_corto": (5, 25, "int"),
    "slope_n": (3, 20, "int"),
    "mult": (1.1, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_largo, n_corto, slope_n, mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    sma_largo = close.rolling(n_largo).mean()
    sma_corto = close.rolling(n_corto).mean()

    sma_largo_prev = sma_largo.shift(slope_n)
    sma_largo_slope = sma_largo - sma_largo_prev

    vol_media_corto = volume.rolling(n_corto).mean()
    vol_ratio = volume / vol_media_corto

    tendencia_alcista = (close > sma_largo) & (sma_largo_slope > 0)
    retroceso_superficial = close < sma_corto
    expansion_tics = vol_ratio > mult

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_corto"] = sma_corto
    out["sma_largo_slope"] = sma_largo_slope
    out["vol_media_corto"] = vol_media_corto
    out["vol_ratio"] = vol_ratio
    out["tendencia_alcista"] = tendencia_alcista
    out["retroceso_superficial"] = retroceso_superficial
    out["expansion_tics"] = expansion_tics

    return out


def generate_signals(df, n_largo, n_corto, slope_n, mult, hold_max):
    close = df["close"]

    ind = indicators(df, n_largo, n_corto, slope_n, mult, hold_max)

    entries_raw = (
        ind["tendencia_alcista"]
        & ind["retroceso_superficial"]
        & ind["expansion_tics"]
    ).fillna(False)

    vuelta_sma_corto = close > ind["sma_corto"]
    rotura_sma_largo = close < ind["sma_largo"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entries_raw_vals = entries_raw.to_numpy()
    vuelta_vals = vuelta_sma_corto.fillna(False).to_numpy()
    rotura_vals = rotura_sma_largo.fillna(False).to_numpy()

    in_position = False
    barras_en_posicion = 0

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries[i] = True
                in_position = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = vuelta_vals[i] or rotura_vals[i] or (barras_en_posicion >= hold_max)
            if salir:
                exits[i] = True
                in_position = False
                barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits