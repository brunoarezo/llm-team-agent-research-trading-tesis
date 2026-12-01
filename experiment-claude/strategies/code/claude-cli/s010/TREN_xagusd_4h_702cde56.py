import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 80, "int"),
    "umbral_entrada": (0.2, 1.2, "float"),
    "umbral_salida": (-0.5, 0.5, "float"),
    "ma_periodo": (50, 200, "int"),
}


def indicators(df, lookback, umbral_entrada, umbral_salida, ma_periodo):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(lookback).std()

    momentum_norm = (close - close.shift(lookback)) / (vol * math.sqrt(lookback))

    ma = close.rolling(ma_periodo).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["vol"] = vol
    out["momentum_norm"] = momentum_norm
    out["ma"] = ma
    out["close"] = close

    return out


def generate_signals(df, lookback, umbral_entrada, umbral_salida, ma_periodo):
    ind = indicators(df, lookback, umbral_entrada, umbral_salida, ma_periodo)

    momentum_norm = ind["momentum_norm"]
    ma = ind["ma"]
    close = df["close"]

    entries = (momentum_norm > umbral_entrada) & (close > ma)
    exits = (momentum_norm < umbral_salida) | (close < ma)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits