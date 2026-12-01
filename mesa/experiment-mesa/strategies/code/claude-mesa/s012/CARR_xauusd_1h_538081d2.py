import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (24, 96, "int"),
    "k": (1.0, 2.5, "float"),
}

HOLD_BARS = 138  # seis jornadas exactas de 23 barras (xauusd 1h, sin barra 00:00)


def indicators(df, n, k):
    n = int(n)
    close = df["close"]

    # retorno a n barras
    r = close / close.shift(n) - 1.0

    # serie de retornos de n barras (misma definicion que r, en cada punto)
    ret_n = close / close.shift(n) - 1.0

    # ventana de escala proporcional al horizonte: 10 * n
    scale_window = 10 * n
    s = ret_n.rolling(window=scale_window, min_periods=scale_window).std()

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["s"] = s
    out["threshold"] = -k * s
    out["cond"] = r < out["threshold"]
    return out


def generate_signals(df, n, k):
    n = int(n)
    ind = indicators(df, n, k)

    cond = ind["cond"].fillna(False)
    s = ind["s"]

    cond_prev = cond.shift(1).fillna(False)

    valid_s = s > 0
    valid_s = valid_s.fillna(False)

    raw_entry = cond & (~cond_prev) & valid_s

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_pos = -1

    raw_entry_arr = raw_entry.to_numpy()

    for i in range(n_bars):
        if not in_position and raw_entry_arr[i]:
            entries.iloc[i] = True
            in_position = True
            entry_pos = i
        elif in_position:
            target_pos = entry_pos + HOLD_BARS
            if i >= target_pos:
                exits.iloc[i] = True
                in_position = False
                entry_pos = -1

    return entries, exits