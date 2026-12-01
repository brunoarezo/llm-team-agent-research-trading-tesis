import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_entrada": (20, 40, "int"),
    "n_salida": (20, 40, "int"),
    "vol_corta": (5, 20, "int"),
    "vol_larga": (30, 80, "int"),
    "vol_ratio": (1.0, 1.6, "float"),
}


def indicators(df, n_entrada, n_salida, vol_corta, vol_larga, vol_ratio):
    close = df["close"]

    canal_alto_entrada = close.shift(1).rolling(n_entrada).max()
    canal_bajo_salida = close.shift(1).rolling(n_salida).min()

    log_ret = np.log(close / close.shift(1))
    vol_reciente = log_ret.rolling(vol_corta).std()
    vol_fondo = log_ret.rolling(vol_larga).std()
    vol_umbral = vol_fondo * vol_ratio

    régimen_expansion = vol_reciente >= vol_umbral

    out = pd.DataFrame(index=df.index)
    out["canal_alto_entrada"] = canal_alto_entrada
    out["canal_bajo_salida"] = canal_bajo_salida
    out["vol_reciente"] = vol_reciente
    out["vol_fondo"] = vol_fondo
    out["vol_umbral"] = vol_umbral
    out["regimen_expansion"] = régimen_expansion.astype(float)
    return out


def generate_signals(df, n_entrada, n_salida, vol_corta, vol_larga, vol_ratio):
    ind = indicators(df, n_entrada, n_salida, vol_corta, vol_larga, vol_ratio)
    close = df["close"]

    ruptura_alcista = close > ind["canal_alto_entrada"]
    filtro_volatilidad = ind["regimen_expansion"] > 0.5

    entries = (ruptura_alcista & filtro_volatilidad).fillna(False)

    ruptura_bajista = close < ind["canal_bajo_salida"]
    exits = ruptura_bajista.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits