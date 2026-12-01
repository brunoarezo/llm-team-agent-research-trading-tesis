import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (5, 30, "int"),        # lookback para rango de ruptura, ATR y media móvil
    "L": (20, 100, "int"),      # ventana histórica para medir el percentil del rango
    "p": (5.0, 40.0, "float"),  # percentil que define "compresión" (en %)
    "C": (1.0, 4.0, "float"),   # múltiplo de ATR para el trailing stop
}


def indicators(df, N, L, p, C):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # Rango de las N barras PREVIAS a la actual (excluye la barra en curso
    # para no mezclar el propio impulso de ruptura con la medición de rango).
    prev_high_max = high.rolling(N).max().shift(1)
    prev_low_min = low.rolling(N).min().shift(1)
    range_N = prev_high_max - prev_low_min

    # Umbral de compresión: percentil p de range_N sobre sus últimos L valores.
    range_threshold = range_N.rolling(L).quantile(p / 100.0)
    compression = (range_N <= range_threshold).astype(float)

    # ATR(N) causal, sin adelantar información.
    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.rolling(N).mean()

    # Media móvil de N barras usada como stop de salida.
    ma = close.rolling(N).mean()

    return pd.DataFrame(
        {
            "range_N": range_N,
            "range_threshold": range_threshold,
            "compression": compression,
            "prev_high_max": prev_high_max,
            "prev_low_min": prev_low_min,
            "atr": atr,
            "ma": ma,
        },
        index=df.index,
    )


def generate_signals(df, N, L, p, C):
    ind = indicators(df, N, L, p, C)

    entries_raw = (ind["compression"] > 0.5) & (df["close"] > ind["prev_high_max"])
    entries_raw = entries_raw.fillna(False)

    close_vals = df["close"].values
    high_vals = df["high"].values
    atr_vals = ind["atr"].values
    ma_vals = ind["ma"].values
    entries_raw_vals = entries_raw.values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    highest = -np.inf

    for i in range(n):
        if not in_pos:
            if entries_raw_vals[i]:
                entries[i] = True
                in_pos = True
                highest = high_vals[i]
        else:
            if high_vals[i] > highest:
                highest = high_vals[i]

            atr_i = atr_vals[i]
            ma_i = ma_vals[i]

            trailing_stop = highest - C * atr_i if not np.isnan(atr_i) else -np.inf
            hit_trailing = close_vals[i] < trailing_stop
            hit_ma = (not np.isnan(ma_i)) and (close_vals[i] < ma_i)

            if hit_trailing or hit_ma:
                exits[i] = True
                in_pos = False
                highest = -np.inf

    return (
        pd.Series(entries, index=df.index),
        pd.Series(exits, index=df.index),
    )