import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (6, 60, "int"),
    "k": (0.7, 2.2, "float"),
}

HOLD_BARS = 48  # constante de salida, no es parámetro


def indicators(df, n, k):
    close = df["close"]
    r = close / close.shift(n) - 1
    s = r.rolling(1000, min_periods=n + 1).std()

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["s"] = s
    out["z"] = r / s
    return out


def generate_signals(df, n, k):
    ind = indicators(df, n, k)
    r = ind["r"]
    s = ind["s"]

    not_midnight = df.index.hour != 0

    cond = (r < -k * s) & (s > 0)
    cond_prev = cond.shift(1).fillna(False)

    raw_entry = cond & (~cond_prev) & not_midnight

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    position_open = False
    exit_idx = None

    for i in range(len(df)):
        if position_open and i == exit_idx:
            exits.iloc[i] = True
            position_open = False
            exit_idx = None

        if (not position_open) and bool(raw_entry.iloc[i]):
            entries.iloc[i] = True
            position_open = True
            target = i + HOLD_BARS
            if target >= len(df):
                exit_idx = None
                position_open = False
                entries.iloc[i] = False
                continue
            while df.index[target].hour == 0:
                target += 1
                if target >= len(df):
                    break
            if target < len(df):
                exit_idx = target
            else:
                entries.iloc[i] = False
                position_open = False

    if position_open and exit_idx is not None and exit_idx < len(df):
        exits.iloc[exit_idx] = True

    return entries, exits