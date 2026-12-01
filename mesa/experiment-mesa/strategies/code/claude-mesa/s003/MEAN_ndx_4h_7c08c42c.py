import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_pull": (4, 24, "int"),
    "eff_min": (0.2, 0.6, "float"),
    "recov": (0.3, 0.9, "float"),
    "hold_max": (4, 30, "int"),
}


def indicators(df, n_pull, eff_min, recov, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [high, prev_close], axis=1
    ).max(axis=1) - pd.concat([low, prev_close], axis=1).min(axis=1)

    camino = tr.rolling(window=n_pull, min_periods=n_pull).sum()
    caida = close.shift(n_pull) - close
    eff = caida / camino.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["camino"] = camino
    out["caida"] = caida
    out["eff"] = eff
    return out


def generate_signals(df, n_pull, eff_min, recov, hold_max):
    close = df["close"]
    ind = indicators(df, n_pull, eff_min, recov, hold_max)
    caida = ind["caida"]
    eff = ind["eff"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    signal = (caida > 0) & (eff >= eff_min) & caida.notna() & eff.notna()

    in_position = False
    entry_idx = None
    p0 = None
    caida0 = None
    bars_held = 0

    for i in range(n):
        if not in_position:
            if i > 0 and signal.iloc[i - 1]:
                # entrada en apertura de la barra i (ejecucion ya representada
                # por marcar la entrada en esta barra; close[i] se usa luego)
                in_position = True
                entry_idx = i
                p0 = close.iloc[i]
                caida0 = caida.iloc[i - 1]
                bars_held = 0
                entries.iloc[i] = True
        else:
            bars_held += 1
            c = close.iloc[i]
            target = p0 + recov * caida0
            stop = p0 - 0.5 * caida0

            hit_stop = c <= stop
            hit_target = c >= target
            hit_time = bars_held >= hold_max

            if hit_stop or hit_target or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = None
                p0 = None
                caida0 = None
                bars_held = 0

    return entries, exits