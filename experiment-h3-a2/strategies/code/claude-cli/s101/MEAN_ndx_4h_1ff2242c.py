import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_caida": (2, 6, "int"),
    "n_corta": (5, 30, "int"),
    "n_larga": (50, 250, "int"),
    "max_hold": (2, 20, "int"),
}


def indicators(df, n_caida, n_corta, n_larga, max_hold):
    close = df["close"]

    retorno_acumulado = close / close.shift(n_caida) - 1.0
    media_corta = close.rolling(window=n_corta, min_periods=n_corta).mean()
    media_larga = close.rolling(window=n_larga, min_periods=n_larga).mean()

    dist_media_corta = close / media_corta - 1.0
    dist_media_larga = close / media_larga - 1.0

    out = pd.DataFrame(index=df.index)
    out["retorno_acumulado"] = retorno_acumulado
    out["media_corta"] = media_corta
    out["media_larga"] = media_larga
    out["dist_media_corta"] = dist_media_corta
    out["dist_media_larga"] = dist_media_larga
    return out


def generate_signals(df, n_caida, n_corta, n_larga, max_hold):
    close = df["close"]
    ind = indicators(df, n_caida, n_corta, n_larga, max_hold)

    condicion_caida = ind["retorno_acumulado"] < 0.0
    condicion_debilidad = close < ind["media_corta"]
    condicion_tendencia = close > ind["media_larga"]

    entries_raw = condicion_caida & condicion_debilidad & condicion_tendencia
    entries_raw = entries_raw.fillna(False)

    exit_recuperacion = (close > ind["media_corta"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entries_vals = entries_raw.to_numpy()
    exit_rec_vals = exit_recuperacion.to_numpy()
    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if entries_vals[i]:
                entries_out[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir_por_recuperacion = exit_rec_vals[i]
            salir_por_tiempo = barras_en_posicion >= max_hold
            if salir_por_recuperacion or salir_por_tiempo:
                exits_out[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits