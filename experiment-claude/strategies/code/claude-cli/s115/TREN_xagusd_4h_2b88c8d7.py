import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (10, 60, "int"),
    "n_salida": (5, 40, "int"),
    "n_tendencia": (20, 120, "int"),
    "vol_mult": (0.8, 2.5, "float"),
}


def indicators(df, n_entrada, n_salida, n_tendencia, vol_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    donchian_high_prev = high.rolling(n_entrada).max().shift(1)
    donchian_low_prev = low.rolling(n_salida).min().shift(1)
    vol_avg_prev = volume.rolling(n_entrada).mean().shift(1)
    sma_tendencia = close.rolling(n_tendencia).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high_prev"] = donchian_high_prev
    out["donchian_low_prev"] = donchian_low_prev
    out["vol_avg_prev"] = vol_avg_prev
    out["vol_threshold"] = vol_avg_prev * vol_mult
    out["sma_tendencia"] = sma_tendencia
    out["volume"] = volume
    out["close"] = close

    return out


def generate_signals(df, n_entrada, n_salida, n_tendencia, vol_mult):
    ind = indicators(df, n_entrada, n_salida, n_tendencia, vol_mult)

    breakout = df["close"] > ind["donchian_high_prev"]
    participacion = df["volume"] > ind["vol_threshold"]
    tendencia_alcista = df["close"] > ind["sma_tendencia"]

    entries = breakout & participacion & tendencia_alcista

    salida_canal = df["close"] < ind["donchian_low_prev"]
    salida_tendencia = df["close"] < ind["sma_tendencia"]

    exits = salida_canal | salida_tendencia

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits