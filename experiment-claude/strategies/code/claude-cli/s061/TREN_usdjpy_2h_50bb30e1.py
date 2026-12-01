import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_fast": (10, 60, "int"),
    "n_slow": (60, 240, "int"),
    "stop_n": (5, 40, "int"),
}


def indicators(df, n_fast, n_slow, stop_n):
    sma_fast = df["close"].rolling(window=n_fast, min_periods=n_fast).mean()
    sma_slow = df["close"].rolling(window=n_slow, min_periods=n_slow).mean()
    # Mínimo de las últimas stop_n barras, excluyendo la barra actual
    # (se aplica primero .min() sobre la ventana y luego se desplaza 1 barra).
    lowest_low = df["low"].rolling(window=stop_n, min_periods=stop_n).min().shift(1)

    out = pd.DataFrame(
        {
            "sma_fast": sma_fast,
            "sma_slow": sma_slow,
            "lowest_low": lowest_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_fast, n_slow, stop_n):
    ind = indicators(df, n_fast, n_slow, stop_n)
    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]
    lowest_low = ind["lowest_low"]

    sma_fast_prev = sma_fast.shift(1)
    sma_slow_prev = sma_slow.shift(1)

    cross_up = (sma_fast > sma_slow) & (sma_fast_prev <= sma_slow_prev)
    cross_down = (sma_fast < sma_slow) & (sma_fast_prev >= sma_slow_prev)

    entries = cross_up & (df["close"] > sma_slow)
    exits = cross_down | (df["close"] < lowest_low)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits