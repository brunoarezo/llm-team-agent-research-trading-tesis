import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (35, 80, "int"),
    "atr_n": (7, 30, "int"),
    "atr_median_n": (100, 300, "int"),
    "n_salida": (10, 40, "int"),
    "n_low_exit": (5, 20, "int"),
}


def indicators(df, n_canal, atr_n, atr_median_n, n_salida, n_low_exit):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal Donchian superior, excluyendo la barra actual
    donchian_high = high.rolling(n_canal).max().shift(1)

    # True range y ATR
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    # Mediana móvil del ATR (200 barras aprox, parametrizable) y comparación
    # en la barra previa a la posible ruptura
    atr_median = atr.rolling(atr_median_n).median()
    atr_below_median_prev = (atr.shift(1) < atr_median.shift(1)).astype(float)

    # Media rápida de salida y mínimo reciente
    sma_exit = close.rolling(n_salida).mean()
    recent_low = low.rolling(n_low_exit).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["atr_below_median_prev"] = atr_below_median_prev
    out["sma_exit"] = sma_exit
    out["recent_low"] = recent_low
    return out


def generate_signals(df, n_canal, atr_n, atr_median_n, n_salida, n_low_exit):
    ind = indicators(df, n_canal, atr_n, atr_median_n, n_salida, n_low_exit)
    close = df["close"]

    entries = (close > ind["donchian_high"]) & (ind["atr_below_median_prev"] > 0.5)
    exits = (close < ind["sma_exit"]) | (close < ind["recent_low"])

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits