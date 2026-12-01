import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "a_min": (2, 5, "int"),
    "hold_max": (8, 24, "int"),
}

_H = [6, 12, 24, 48, 96]


def _agreement(df):
    close = df["close"]
    agree = pd.Series(0, index=df.index, dtype=float)
    for h in _H:
        prior = close.shift(h)
        up = (close > prior).astype(float)
        up[prior.isna()] = np.nan
        agree = agree.add(up, fill_value=0)
    # mark rows where all horizons are available; earlier rows get partial/garbage
    min_hist = max(_H)
    agree.iloc[:min_hist] = np.nan
    return agree


def indicators(df, a_min, hold_max):
    agree = _agreement(df)
    out = pd.DataFrame(index=df.index)
    out["agreement"] = agree
    out["a_min"] = a_min
    return out


def generate_signals(df, a_min, hold_max):
    agree = _agreement(df)
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    a_prev = agree.shift(1)

    # Cruce al alza: A_t >= a_min y A_(t-1) <= a_min - 1 (colapso fijo en 1 nivel)
    cross_up = (agree >= a_min) & (a_prev <= a_min - 1) & agree.notna() & a_prev.notna()
    # Cruce a la baja: A_t < a_min
    cross_down = (agree < a_min) & agree.notna()

    in_position = False
    bars_held = 0
    i = 0
    idx = df.index

    for i in range(n):
        if in_position:
            bars_held += 1
            if cross_down.iloc[i] or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if cross_up.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits