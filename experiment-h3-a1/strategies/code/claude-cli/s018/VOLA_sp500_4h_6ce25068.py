import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "v": (5, 30, "int"),
    "w": (0.5, 1.5, "float"),
    "n": (10, 100, "int"),
}


def indicators(df, v, w, n):
    log_ret = np.log(df["close"] / df["close"].shift(1))

    vol_corta = log_ret.rolling(window=v).std()
    vol_larga = log_ret.rolling(window=6 * v).std()
    sma = df["close"].rolling(window=n).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["vol_corta"] = vol_corta
    out["vol_larga"] = vol_larga
    out["umbral_vol"] = w * vol_larga
    out["sma"] = sma
    out["ratio_vol"] = vol_corta / vol_larga

    return out


def generate_signals(df, v, w, n):
    ind = indicators(df, v, w, n)

    vol_corta = ind["vol_corta"]
    umbral_vol = ind["umbral_vol"]
    close = df["close"]
    sma = ind["sma"]

    regimen_calmo = vol_corta < umbral_vol
    tendencia_alcista = close > sma

    entries = (regimen_calmo & tendencia_alcista).fillna(False)

    regimen_estres = vol_corta >= umbral_vol
    tendencia_bajista = close <= sma

    exits = (regimen_estres | tendencia_bajista).fillna(False)

    return entries, exits