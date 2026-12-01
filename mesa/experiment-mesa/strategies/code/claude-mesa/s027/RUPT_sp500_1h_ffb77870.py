import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "w": (30, 150, "int"),
    "touches": (1, 4, "int"),
    "tol": (0.2, 1.2, "float"),
}


def indicators(df, w, touches, tol):
    high = df["high"].values.astype(float)
    low = df["low"].values.astype(float)
    close = df["close"].values.astype(float)
    n = len(df)

    prev_close = pd.Series(close).shift(1).values

    tr = np.maximum(
        high - low,
        np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)),
    )
    # ATR20: media de los 20 ultimos rangos verdaderos medidos hasta t-1
    atr20 = pd.Series(tr).rolling(window=20, min_periods=20).mean().shift(1).values

    # L: maximo de los maximos de las w barras que terminan en t-1
    L = pd.Series(high).rolling(window=w, min_periods=w).max().shift(1).values

    n_blocks = max(int(w) // 6, 1)
    w_eff = n_blocks * 6

    attacks = np.full(n, np.nan)
    for t in range(n):
        if t - w_eff < 0:
            continue
        if np.isnan(L[t]) or np.isnan(atr20[t]):
            continue
        thresh = L[t] - tol * atr20[t]
        window_high = high[t - w_eff:t]  # bars t-w_eff .. t-1, estrictamente anteriores a t
        blocks = window_high.reshape(n_blocks, 6)
        hit = np.any(blocks >= thresh, axis=1)
        attacks[t] = np.sum(hit)

    out = pd.DataFrame(
        {
            "L": L,
            "atr20": atr20,
            "attacks": attacks,
            "threshold_exit": L - 0.5 * atr20,
        },
        index=df.index,
    )
    return out


def generate_signals(df, w, touches, tol):
    ind = indicators(df, w, touches, tol)
    close = df["close"].values.astype(float)
    L = ind["L"].values
    atr20 = ind["atr20"].values
    attacks = ind["attacks"].values
    n = len(df)

    hour = df.index.hour.values
    operable = hour != 0

    valid = ~(np.isnan(L) | np.isnan(atr20) | np.isnan(attacks))
    decision = valid & operable & (close > L) & (attacks >= touches)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    HOLD = 40

    in_position = False
    entry_bar = -1
    frozen_L = np.nan
    frozen_atr = np.nan

    i = 0
    while i < n:
        if not in_position:
            if decision[i]:
                j = i + 1
                while j < n and not operable[j]:
                    j += 1
                if j < n:
                    entries[j] = True
                    in_position = True
                    entry_bar = j
                    frozen_L = L[i]
                    frozen_atr = atr20[i]
                    i = j
                    continue
            i += 1
        else:
            broke = close[i] < (frozen_L - 0.5 * frozen_atr)
            timed_out = (i - entry_bar) >= HOLD
            if broke or timed_out:
                k = i + 1
                while k < n and not operable[k]:
                    k += 1
                if k < n:
                    exits[k] = True
                    i = k
                else:
                    i = n
                in_position = False
                continue
            i += 1

    entries_s = pd.Series(entries, index=df.index, dtype=bool)
    exits_s = pd.Series(exits, index=df.index, dtype=bool)
    return entries_s, exits_s