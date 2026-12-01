import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "m": (5, 40, "int"),        # ventana para TR medio y media móvil de referencia
    "r": (0.3, 1.3, "float"),   # umbral relativo de contracción del rango verdadero
    "hold_max": (3, 25, "int"), # barras máximas en posición
}


def indicators(df, m, r, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)

    # True range clásico (solo usa la barra actual y el cierre previo -> causal)
    tr_components = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    )
    true_range = tr_components.max(axis=1)

    tr_avg = true_range.rolling(window=m, min_periods=m).mean()
    ma = close.rolling(window=m, min_periods=m).mean()

    contraction_ratio = true_range / tr_avg
    body_down = (close < open_).astype(float)

    out = pd.DataFrame(
        {
            "true_range": true_range,
            "tr_avg": tr_avg,
            "ma": ma,
            "contraction_ratio": contraction_ratio,
            "body_down": body_down,
        },
        index=df.index,
    )
    return out


def generate_signals(df, m, r, hold_max):
    ind = indicators(df, m, r, hold_max)

    close = df["close"]
    open_ = df["open"]
    ma = ind["ma"]
    true_range = ind["true_range"]
    tr_avg = ind["tr_avg"]

    cond_body_t = close < open_
    cond_body_prev = cond_body_t.shift(1)
    cond_contraction = true_range < (r * tr_avg)
    cond_below_ma = close < ma

    entries_raw = cond_body_t & cond_body_prev & cond_contraction & cond_below_ma
    entries_raw = entries_raw.fillna(False)

    cross_above_ma = (close > ma) & (close.shift(1) <= ma.shift(1))
    cross_above_ma = cross_above_ma.fillna(False)

    n = len(df)
    entries_vals = entries_raw.to_numpy(copy=True)
    cross_vals = cross_above_ma.to_numpy(copy=True)

    # Construimos listas nuevas (nunca escribimos sobre arrays derivados del
    # DataFrame original) para evitar cualquier problema de arrays read-only.
    entries_out = [False] * n
    exits_out = [False] * n

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                bars_in_pos = 0
                entries_out[i] = True
        else:
            bars_in_pos += 1
            if cross_vals[i] or bars_in_pos >= hold_max:
                exits_out[i] = True
                in_position = False

    entries = pd.Series(entries_out, index=df.index, dtype=bool)
    exits = pd.Series(exits_out, index=df.index, dtype=bool)

    return entries, exits