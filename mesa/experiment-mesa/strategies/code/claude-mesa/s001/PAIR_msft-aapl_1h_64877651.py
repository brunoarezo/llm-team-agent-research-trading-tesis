import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lb_len": (24, 96, "int"),
    "z_thr": (1.2, 2.4, "float"),
}

Z_EXIT = 0.5
Z_STOP = 4.0


def indicators(df_a, df_b, lb_len, z_thr):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.reindex(idx)
    close_b = close_b.reindex(idx)

    spread = np.log(close_a / close_b)
    mu = spread.shift(1).rolling(window=lb_len, min_periods=lb_len).mean()
    sd = spread.shift(1).rolling(window=lb_len, min_periods=lb_len).std()

    z = (spread - mu) / sd
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["mu"] = mu
    out["sd"] = sd
    out["z"] = z

    out = out.reindex(df_a.index)
    return out


def generate_signals(df_a, df_b, lb_len, z_thr):
    ind = indicators(df_a, df_b, lb_len, z_thr)
    z = ind["z"]

    idx = df_a.index
    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread

    z_vals = z.values
    n = len(idx)

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if zi <= -z_thr:
                entries_long.iloc[i] = True
                position = 1
            elif zi >= z_thr:
                entries_short.iloc[i] = True
                position = -1
        elif position == 1:
            if abs(zi) <= Z_EXIT or zi <= -Z_STOP:
                exits_long.iloc[i] = True
                position = 0
        elif position == -1:
            if abs(zi) <= Z_EXIT or zi >= Z_STOP:
                exits_short.iloc[i] = True
                position = 0

    return entries_long, exits_long, entries_short, exits_short