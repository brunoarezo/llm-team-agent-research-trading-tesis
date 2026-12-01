import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_hi": (30, 90, "int"),
    "k_lo": (0.8, 2.0, "float"),
    "k_hi": (1.5, 3.0, "float"),
    "h": (4, 20, "int"),
}


def indicators(df, n_hi, k_lo, k_hi, h):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr24 = tr.rolling(window=24, min_periods=24).mean()

    # techo = maximo de los high de las n_hi barras CERRADAS anteriores a la actual
    techo = high.shift(1).rolling(window=n_hi, min_periods=n_hi).max()

    dd = (techo - close) / atr24

    is_midnight = df.index.hour == 0

    out = pd.DataFrame(index=df.index)
    out["atr24"] = atr24
    out["techo"] = techo
    out["dd"] = dd
    out["is_midnight"] = is_midnight
    return out


def generate_signals(df, n_hi, k_lo, k_hi, h):
    ind = indicators(df, n_hi, k_lo, k_hi, h)
    close = df["close"]
    techo = ind["techo"]
    dd = ind["dd"]
    is_midnight = ind["is_midnight"]
    operable = ~is_midnight

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    valid = dd.notna() & techo.notna()
    in_band = valid & (dd >= k_lo) & (dd <= k_hi)

    hard_stop = 20  # tope duro estrictamente por encima de la rejilla de h (max 20)
    k_hi_double = 2.0 * k_hi

    position_open = False
    entry_index = -1

    close_vals = close.values
    techo_vals = techo.values
    dd_vals = dd.values
    operable_vals = operable.values
    in_band_vals = in_band.values
    valid_vals = valid.values

    for i in range(n):
        if not operable_vals[i]:
            continue

        if position_open:
            bars_held = i - entry_index
            cond_a = valid_vals[i] and (close_vals[i] >= techo_vals[i])
            cond_b = valid_vals[i] and (dd_vals[i] > k_hi_double)
            cond_c = bars_held >= h
            cond_hardstop = bars_held >= hard_stop

            if cond_a or cond_b or cond_c or cond_hardstop:
                exits.iloc[i] = True
                position_open = False
                entry_index = -1
            continue

        if not position_open and in_band_vals[i]:
            entries.iloc[i] = True
            position_open = True
            entry_index = i

    return entries, exits