import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "m": (20, 120, "int"),
    "d": (0.3, 2.0, "float"),
    "h": (1, 10, "int"),
}


def indicators(df, m, d, h):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    # S = maximo de los cierres de las m barras ANTERIORES (t-m .. t-1)
    S = close.shift(1).rolling(window=m, min_periods=m).max()

    threshold = S - d * atr

    out = pd.DataFrame(
        {
            "S": S,
            "atr": atr,
            "threshold": threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, m, d, h):
    ind = indicators(df, m, d, h)

    close = df["close"].to_numpy()
    S_vals = ind["S"].to_numpy()
    threshold = ind["threshold"].to_numpy()

    try:
        hours = df.index.hour.to_numpy()
    except AttributeError:
        hours = np.full(len(df), -1)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    max_hold = int(min(h, 10))  # tope duro de 10 barras

    in_position = False
    S_frozen = np.nan
    bars_held = 0

    for t in range(n):
        if not in_position:
            th = threshold[t]
            if (
                not math.isnan(th)
                and not math.isnan(close[t])
                and close[t] <= th
                and hours[t] != 0
            ):
                entries[t] = True
                in_position = True
                S_frozen = S_vals[t]
                bars_held = 0
            continue

        # hay posicion abierta
        bars_held += 1
        hit_target = (not math.isnan(S_frozen)) and close[t] >= S_frozen
        hit_time = bars_held >= max_hold

        if hit_target or hit_time:
            if hours[t] == 0:
                # regla de la barra de medianoche: se posterga la salida
                continue
            exits[t] = True
            in_position = False
            S_frozen = np.nan
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits