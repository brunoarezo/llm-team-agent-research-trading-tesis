import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (10, 80, "int"),
    "n_salida": (5, 30, "int"),
    "vol_corto": (5, 30, "int"),
    "vol_largo": (40, 150, "int"),
    "vol_ratio": (0.5, 1.5, "float"),
}


def indicators(df, n_canal, n_salida, vol_corto, vol_largo, vol_ratio):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    canal_max = high.shift(1).rolling(window=n_canal, min_periods=n_canal).max()
    canal_min_salida = low.shift(1).rolling(window=n_salida, min_periods=n_salida).min()

    log_ret = np.log(close / close.shift(1))

    vol_corta = log_ret.rolling(window=vol_corto, min_periods=vol_corto).std()
    vol_larga = log_ret.rolling(window=vol_largo, min_periods=vol_largo).std()

    vol_umbral = vol_largo_ * 0.0 if False else vol_larga * vol_ratio

    out = pd.DataFrame(index=df.index)
    out["canal_max_entrada"] = canal_max
    out["canal_min_salida"] = canal_min_salida
    out["vol_corta"] = vol_corta
    out["vol_larga"] = vol_larga
    out["vol_umbral"] = vol_umbral
    out["vol_comprimida"] = vol_corta < vol_umbral
    return out


def generate_signals(df, n_canal, n_salida, vol_corto, vol_largo, vol_ratio):
    ind = indicators(df, n_canal, n_salida, vol_corto, vol_largo, vol_ratio)
    close = df["close"]

    ruptura_alcista = close > ind["canal_max_entrada"]
    vol_comprimida = ind["vol_comprimida"]

    entries = (ruptura_alcista & vol_comprimida).fillna(False)

    ruptura_bajista = close < ind["canal_min_salida"]
    exits = ruptura_bajista.fillna(False)

    return entries, exits