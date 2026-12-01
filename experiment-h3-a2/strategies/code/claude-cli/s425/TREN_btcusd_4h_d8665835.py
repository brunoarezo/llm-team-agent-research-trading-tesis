import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "er_lookback": (10, 80, "int"),
    "er_umbral": (0.15, 0.65, "float"),
    "er_exit": (0.05, 0.30, "float"),
    "ma_len": (30, 220, "int"),
}


def indicators(df, er_lookback, er_umbral, er_exit, ma_len):
    close = df["close"]

    # Distancia neta recorrida en las últimas er_lookback barras
    net_change = (close - close.shift(er_lookback)).abs()

    # Suma de variaciones absolutas barra a barra (longitud total del camino)
    bar_change = close.diff().abs()
    path_length = bar_change.rolling(window=er_lookback, min_periods=er_lookback).sum()

    # Efficiency ratio de Kaufman, acotado en [0,1]; denominador cero -> er=0
    er = net_change / path_length
    er = er.replace([np.inf, -np.inf], np.nan)
    er = er.where(path_length > 0, 0.0)
    er = er.fillna(0.0)
    er = er.clip(lower=0.0, upper=1.0)

    # Dirección del tramo medido (positivo = al alza)
    direction = close - close.shift(er_lookback)

    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["er"] = er
    out["direction"] = direction
    out["ma"] = ma
    out["close"] = close
    return out


def generate_signals(df, er_lookback, er_umbral, er_exit, ma_len):
    ind = indicators(df, er_lookback, er_umbral, er_exit, ma_len)

    er = ind["er"]
    direction = ind["direction"]
    ma = ind["ma"]
    close = ind["close"]

    valid = er.notna() & ma.notna() & direction.notna()

    entries = (er > er_umbral) & (direction > 0) & (close > ma) & valid
    entries = entries.fillna(False)

    close_below_ma = close < ma
    close_below_ma_prev = close_below_ma.shift(1).fillna(False)
    cross_below_ma = close_below_ma & (~close_below_ma_prev)

    exits = ((er < er_exit) | cross_below_ma) & valid
    exits = exits.fillna(False)

    return entries, exits