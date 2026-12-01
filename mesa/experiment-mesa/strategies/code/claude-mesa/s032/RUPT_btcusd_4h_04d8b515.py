import pandas as pd
import numpy as np

PARAM_SPACE = {
    "K": (20, 70, "int"),
    "M": (3, 15, "int"),
    "hold_max": (2, 15, "int"),
}


def indicators(df, K, M, hold_max):
    close = df["close"]

    hi = close.rolling(K).max()
    base = hi.rolling(M).mean()
    techo = base.shift(1)

    ma = close.rolling(24).mean().shift(1)

    out = pd.DataFrame(index=df.index)
    out["hi"] = hi
    out["base"] = base
    out["techo"] = techo
    out["ma"] = ma
    return out


def generate_signals(df, K, M, hold_max):
    close = df["close"]
    idx = df.index

    ind = indicators(df, K, M, hold_max)
    techo = ind["techo"]
    ma = ind["ma"]

    hour = pd.Series(idx.hour, index=idx)
    operable = hour != 0

    techo_prev = techo.shift(1)
    close_prev = close.shift(1)

    cond_a = close > techo
    cond_b = close_prev <= techo_prev
    cond_valid = techo.notna() & techo_prev.notna()

    raw_entry_signal = cond_a & cond_b & cond_valid & operable

    n = len(df)
    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    in_position = False
    entry_i = -1
    pending_exit = False

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            cond_i = bars_held >= hold_max
            if pd.notna(ma.iloc[i]):
                cond_ii = close.iloc[i] < ma.iloc[i]
            else:
                cond_ii = False
            want_exit = cond_i or cond_ii

            if want_exit:
                if operable.iloc[i]:
                    exits.iloc[i] = True
                    in_position = False
                    pending_exit = False
                else:
                    pending_exit = True
            elif pending_exit:
                if operable.iloc[i]:
                    exits.iloc[i] = True
                    in_position = False
                    pending_exit = False
        else:
            if bool(raw_entry_signal.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                entry_i = i
                pending_exit = False

    return entries, exits