import numpy as np
import pandas as pd

PARAM_SPACE = {
    "N": (10, 60, "int"),
    "M": (5, 25, "int"),
    "H": (10, 50, "int"),
    "atr_fast": (5, 20, "int"),
    "atr_slow": (30, 80, "int"),
}


def indicators(df, N, M, H, atr_fast, atr_slow):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Máximo de las últimas N barras EXCLUYENDO la actual (breakout de continuación)
    prior_max = high.rolling(window=N, min_periods=N).max().shift(1)

    # Posición del cierre dentro del rango de la propia barra (0 = mínimo, 1 = máximo)
    bar_range = (high - low)
    close_pos = (close - low) / bar_range.replace(0.0, np.nan)

    # True range y ATR rápido / lento para medir expansión de volatilidad
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_fast_ma = tr.rolling(window=atr_fast, min_periods=atr_fast).mean()
    atr_slow_ma = tr.rolling(window=atr_slow, min_periods=atr_slow).mean()

    # Media móvil de salida
    sma_exit = close.rolling(window=M, min_periods=M).mean()

    out = pd.DataFrame(
        {
            "prior_max": prior_max,
            "close_pos": close_pos,
            "true_range": tr,
            "atr_fast": atr_fast_ma,
            "atr_slow": atr_slow_ma,
            "sma_exit": sma_exit,
        },
        index=df.index,
    )
    return out


def generate_signals(df, N, M, H, atr_fast, atr_slow):
    ind = indicators(df, N, M, H, atr_fast, atr_slow)
    close = df["close"]

    breakout = close > ind["prior_max"]
    upper_third = ind["close_pos"] >= (2.0 / 3.0)
    vol_expansion = ind["atr_fast"] > ind["atr_slow"]

    raw_entry = (breakout & upper_third & vol_expansion).fillna(False).to_numpy()
    sma_vals = ind["sma_exit"].to_numpy()
    close_vals = close.to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
        else:
            sma_i = sma_vals[i]
            cond_sma = (not np.isnan(sma_i)) and (close_vals[i] < sma_i)
            cond_h = (i - entry_idx) >= H
            if cond_sma or cond_h:
                exits_arr[i] = True
                in_position = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits