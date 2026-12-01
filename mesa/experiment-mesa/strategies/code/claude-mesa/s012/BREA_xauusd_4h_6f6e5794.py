import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "n": (12, 120, "int"),
    "k": (0.5, 2.2, "float"),
}


def _n_effective(n):
    # n debe ser multiplo de 6 (la tenencia conserva la hora de entrada)
    m = int(round(n / 6.0))
    if m < 1:
        m = 1
    return m * 6


def indicators(df, n, k):
    n_eff = _n_effective(n)

    close = df["close"]
    volume = df["volume"]

    pv = close * volume
    sum_pv = pv.rolling(n_eff, min_periods=n_eff).sum()
    sum_v = volume.rolling(n_eff, min_periods=n_eff).sum()

    v = sum_pv / sum_v
    d = (close - v) / v
    s = d.rolling(n_eff, min_periods=n_eff).std()

    out = pd.DataFrame(index=df.index)
    out["v"] = v
    out["d"] = d
    out["s"] = s
    out["umbral"] = k * s
    return out


def generate_signals(df, n, k):
    n_eff = _n_effective(n)
    ind = indicators(df, n, k)

    d = ind["d"]
    s = ind["s"]

    cond_raw = (d > k * s) & (s > 0)
    cond_raw = cond_raw.fillna(False)

    prev_cond = cond_raw.shift(1).fillna(False)
    first_cross = cond_raw & (~prev_cond)

    hour = pd.Series(df.index.hour, index=df.index)
    hour_ok = hour.isin([4, 8, 12, 16, 20])

    entries_candidate = (first_cross & hour_ok).to_numpy()

    n_bars = len(df)
    entries_final = np.zeros(n_bars, dtype=bool)
    exits_final = np.zeros(n_bars, dtype=bool)

    i = 0
    blocked_until = -1  # indice hasta el cual hay posicion abierta (inclusive)
    while i < n_bars:
        if entries_candidate[i] and i > blocked_until:
            entries_final[i] = True
            exit_idx = i + n_eff
            if exit_idx >= n_bars:
                exit_idx = n_bars - 1
            exits_final[exit_idx] = True
            blocked_until = exit_idx
        i += 1

    entries = pd.Series(entries_final, index=df.index)
    exits = pd.Series(exits_final, index=df.index)

    return entries, exits