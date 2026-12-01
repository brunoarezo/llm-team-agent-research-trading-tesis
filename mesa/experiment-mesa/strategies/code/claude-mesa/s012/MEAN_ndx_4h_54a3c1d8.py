import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_shock": (1.2, 3.5, "float"),
    "n_vol": (20, 150, "int"),
}

HOLD_BARS = 6  # jornada de broker completa (6 barras de 4h)


def indicators(df, k_shock, n_vol):
    n_vol = int(n_vol)

    close = df["close"]
    r = close / close.shift(1) - 1.0

    # sigma de los retornos por barra, calculada sobre n_vol barras previas,
    # excluyendo la barra en curso (shift(1) antes de rolling)
    sr = r.shift(1).rolling(window=n_vol, min_periods=n_vol).std()

    # hora de broker de cada barra
    hour = pd.Series(df.index.hour, index=df.index)
    allowed_hour = hour.isin([4, 8, 12, 16, 20])

    threshold = -k_shock * sr

    out = pd.DataFrame(index=df.index)
    out["r_t"] = r
    out["sr_t"] = sr
    out["threshold"] = threshold
    out["allowed_hour"] = allowed_hour
    return out


def generate_signals(df, k_shock, n_vol):
    ind = indicators(df, k_shock, n_vol)

    r_t = ind["r_t"]
    sr_t = ind["sr_t"]
    allowed_hour = ind["allowed_hour"]

    raw_entry = (
        allowed_hour
        & (sr_t > 0)
        & (r_t < -k_shock * sr_t)
    )
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if bars_held >= HOLD_BARS:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits