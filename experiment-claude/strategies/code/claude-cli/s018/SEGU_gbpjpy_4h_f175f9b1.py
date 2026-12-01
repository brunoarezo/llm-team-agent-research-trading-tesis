import pandas as pd
import numpy as np

PARAM_SPACE = {
    "v": (5, 30, "int"),
    "m": (2, 8, "int"),
    "w": (0.5, 1.5, "float"),
    "w_salida": (1.0, 2.5, "float"),
    "n": (10, 60, "int"),
}


def indicators(df, v, m, w, w_salida, n):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    vol_corta = log_ret.rolling(window=v, min_periods=v).std()
    vol_larga = log_ret.rolling(window=m * v, min_periods=m * v).std()

    ratio_vol = vol_corta / vol_larga
    sma_n = close.rolling(window=n, min_periods=n).mean()

    regimen_calma = ratio_vol < w
    regimen_liquidacion = ratio_vol > w_salida
    tendencia_alcista = close > sma_n
    tendencia_bajista = close < sma_n

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["vol_corta"] = vol_corta
    out["vol_larga"] = vol_larga
    out["ratio_vol"] = ratio_vol
    out["sma_n"] = sma_n
    out["regimen_calma"] = regimen_calma
    out["regimen_liquidacion"] = regimen_liquidacion
    out["tendencia_alcista"] = tendencia_alcista
    out["tendencia_bajista"] = tendencia_bajista
    return out


def generate_signals(df, v, m, w, w_salida, n):
    ind = indicators(df, v, m, w, w_salida, n)

    entries = (ind["regimen_calma"] & ind["tendencia_alcista"]).fillna(False)
    exits = (ind["regimen_liquidacion"] | ind["tendencia_bajista"]).fillna(False)

    return entries, exits