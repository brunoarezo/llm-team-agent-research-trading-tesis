import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (10, 40, "int"),
    "pct_compresion": (0.15, 0.5, "float"),
    "n_hist": (60, 250, "int"),
    "n_tendencia": (50, 250, "int"),
    "exit_n": (5, 30, "int"),
}


def indicators(df, n_canal, pct_compresion, n_hist, n_tendencia, exit_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    canal_high = high.rolling(n_canal).max()
    canal_low = low.rolling(n_canal).min()
    ancho = (canal_high - canal_low) / close

    rango_pct = ancho.rolling(n_hist).rank(pct=True)

    sma_tendencia = close.rolling(n_tendencia).mean()

    salida_low = low.rolling(exit_n).min()

    out = pd.DataFrame(index=df.index)
    out["canal_high"] = canal_high
    out["canal_low"] = canal_low
    out["ancho"] = ancho
    out["rango_pct"] = rango_pct
    out["sma_tendencia"] = sma_tendencia
    out["salida_low"] = salida_low
    return out


def generate_signals(df, n_canal, pct_compresion, n_hist, n_tendencia, exit_n):
    ind = indicators(df, n_canal, pct_compresion, n_hist, n_tendencia, exit_n)
    close = df["close"]

    ancho_prev = ind["ancho"].shift(1)
    rango_pct_prev = ind["rango_pct"].shift(1)
    compresion_prev = rango_pct_prev <= pct_compresion

    canal_high_prev = ind["canal_high"].shift(1)
    ruptura = close > canal_high_prev

    tendencia_ok = close > ind["sma_tendencia"]

    entries = compresion_prev & ruptura & tendencia_ok
    entries = entries.fillna(False)

    salida_low_prev = ind["salida_low"].shift(1)
    exits = close < salida_low_prev
    exits = exits.fillna(False)

    return entries, exits