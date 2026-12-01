import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_dias": (5, 11, "int"),
    "k": (0.3, 2.0, "float"),
}


def indicators(df, n_dias, k):
    n = 6 * int(n_dias)

    close = df["close"]
    r = close / close.shift(n) - 1.0

    ret_n = close / close.shift(n) - 1.0
    s = ret_n.rolling(window=1500, min_periods=200).std()

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["s"] = s
    out["umbral"] = k * s
    return out


def generate_signals(df, n_dias, k):
    n = 6 * int(n_dias)

    ind = indicators(df, n_dias, k)
    r = ind["r"]
    s = ind["s"]

    cond = (r > k * s) & (s > 0)
    cond = cond.fillna(False)

    cond_prev = cond.shift(1).fillna(False)
    first_cross = cond & (~cond_prev)

    hour = df.index.hour
    hora_valida = pd.Series(np.isin(hour, [4, 8, 12, 16, 20]), index=df.index)

    entries_raw = (first_cross & hora_valida).to_numpy(copy=True)

    n_rows = len(df)
    entries = np.zeros(n_rows, dtype=bool)
    exits = np.zeros(n_rows, dtype=bool)

    position_open = False
    exit_idx = -1

    for i in range(n_rows):
        if position_open and i == exit_idx:
            exits[i] = True
            position_open = False

        if not position_open and entries_raw[i]:
            entries[i] = True
            position_open = True
            exit_idx = i + n

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits