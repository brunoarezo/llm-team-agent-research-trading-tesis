import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_lookback": (10, 100, "int"),
    "act_corta": (2, 15, "int"),
    "act_larga": (40, 300, "int"),
    "act_ratio": (0.8, 2.0, "float"),
}


def indicators(df, ma_lookback, act_corta, act_larga, act_ratio):
    close = df["close"]
    volume = df["volume"]

    ma = close.rolling(window=ma_lookback, min_periods=ma_lookback).mean()
    ma_prev = ma.shift(ma_lookback)
    ma_slope_up = ma > ma_prev

    act_corta_media = volume.rolling(window=act_corta, min_periods=act_corta).mean()
    act_larga_mediana = volume.rolling(window=act_larga, min_periods=act_larga).median()

    actividad_ratio = act_corta_media / act_larga_mediana

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ma_prev"] = ma_prev
    out["ma_slope_up"] = ma_slope_up.astype(float)
    out["act_corta_media"] = act_corta_media
    out["act_larga_mediana"] = act_larga_mediana
    out["actividad_ratio"] = actividad_ratio
    out["close_above_ma"] = (close > ma).astype(float)
    return out


def generate_signals(df, ma_lookback, act_corta, act_larga, act_ratio):
    close = df["close"]
    volume = df["volume"]

    ma = close.rolling(window=ma_lookback, min_periods=ma_lookback).mean()
    ma_prev = ma.shift(ma_lookback)
    ma_slope_up = ma > ma_prev

    act_corta_media = volume.rolling(window=act_corta, min_periods=act_corta).mean()
    act_larga_mediana = volume.rolling(window=act_larga, min_periods=act_larga).median()

    close_above_ma = close > ma
    actividad_suficiente = act_corta_media >= (act_ratio * act_larga_mediana)

    entries = close_above_ma & ma_slope_up & actividad_suficiente
    entries = entries.fillna(False)

    close_below_ma = close < ma
    actividad_insuficiente = act_corta_media < act_larga_mediana

    exits = close_below_ma | actividad_insuficiente
    exits = exits.fillna(False)

    return entries, exits