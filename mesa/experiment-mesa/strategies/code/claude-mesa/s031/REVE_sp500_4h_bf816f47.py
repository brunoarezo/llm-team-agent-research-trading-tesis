import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "d": (15, 90, "float"),
    "w": (2, 6, "int"),
    "f": (0.25, 0.85, "float"),
    "g": (25, 90, "float"),
    "h": (3, 12, "int"),
}


def indicators(df, d, w, f, g, h):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    close_shift_w = close.shift(w)
    concession_bps = (close_shift_w - close) / close_shift_w * 10000.0

    rng = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / rng

    out = pd.DataFrame(index=df.index)
    out["concession_bps"] = concession_bps
    out["close_pos_in_range"] = close_pos
    out["range"] = rng
    return out


def generate_signals(df, d, w, f, g, h):
    ind = indicators(df, d, w, f, g, h)
    concession_bps = ind["concession_bps"]
    close_pos = ind["close_pos_in_range"]

    hour = df.index.hour
    operable = hour != 0

    cond_concession = concession_bps >= d
    cond_absorbed = close_pos >= f

    entries = cond_concession & cond_absorbed & operable
    entries = entries.fillna(False)

    close = df["close"]
    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    hour_vals = hour

    for i in entry_idx:
        entry_price = close_vals[i]
        target_price = entry_price * (1 + g / 10000.0)
        exit_pos = None
        last_bar = min(i + h, n - 1)
        for j in range(i + 1, last_bar + 1):
            if close_vals[j] >= target_price:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = last_bar
        # si la barra de salida es medianoche, mover a la siguiente operable
        while exit_pos < n - 1 and hour_vals[exit_pos] == 0:
            exit_pos += 1
        exits.iloc[exit_pos] = True

    return entries, exits