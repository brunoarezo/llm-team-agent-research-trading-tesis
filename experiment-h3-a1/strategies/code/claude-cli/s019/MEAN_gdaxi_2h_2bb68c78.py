import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corta": (5, 30, "int"),
    "n_larga": (50, 200, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n_corta, n_larga, hold_max):
    close = df["close"]

    sma_corta = close.rolling(window=n_corta, min_periods=n_corta).mean()
    sma_larga = close.rolling(window=n_larga, min_periods=n_larga).mean()

    close_prev1 = close.shift(1)
    close_prev2 = close.shift(2)

    dos_bajadas = (close < close_prev1) & (close_prev1 < close_prev2)
    debajo_corta = close < sma_corta
    encima_larga = close > sma_larga

    out = pd.DataFrame(index=df.index)
    out["sma_corta"] = sma_corta
    out["sma_larga"] = sma_larga
    out["dos_bajadas"] = dos_bajadas.astype(float)
    out["debajo_corta"] = debajo_corta.astype(float)
    out["encima_larga"] = encima_larga.astype(float)
    out["dist_corta"] = close - sma_corta
    out["dist_larga"] = close - sma_larga

    return out


def generate_signals(df, n_corta, n_larga, hold_max):
    close = df["close"]

    sma_corta = close.rolling(window=n_corta, min_periods=n_corta).mean()
    sma_larga = close.rolling(window=n_larga, min_periods=n_larga).mean()

    close_prev1 = close.shift(1)
    close_prev2 = close.shift(2)

    dos_bajadas = (close < close_prev1) & (close_prev1 < close_prev2)
    debajo_corta = close < sma_corta
    encima_larga = close > sma_larga

    condicion_entrada = dos_bajadas & debajo_corta & encima_larga
    condicion_entrada = condicion_entrada.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    idx = df.index
    close_vals = close.values
    sma_corta_vals = sma_corta.values
    cond_entrada_vals = condicion_entrada.values

    n = len(df)
    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salida_por_media = (
                not np.isnan(sma_corta_vals[i]) and close_vals[i] > sma_corta_vals[i]
            )
            salida_por_tiempo = barras_en_posicion >= hold_max
            if salida_por_media or salida_por_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if cond_entrada_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0

    return entries, exits