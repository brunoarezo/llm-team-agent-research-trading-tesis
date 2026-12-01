import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_res": (24, 200, "int"),
    "k_in": (1.2, 3.2, "float"),
}


def indicators(df, w_res, k_in):
    close = df["close"]
    media = close.rolling(window=w_res, min_periods=w_res).mean()
    res = close - media
    s = res.rolling(window=5 * w_res, min_periods=w_res).std()
    z = res / s.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["res"] = res
    out["s"] = s
    out["z"] = z
    return out


def generate_signals(df, w_res, k_in):
    ind = indicators(df, w_res, k_in)
    z = ind["z"]
    s = ind["s"]

    z_prev = z.shift(1)

    not_midnight = df.index.hour != 0

    cross_in = (z <= -k_in) & (z_prev > -k_in)
    valid = s.notna() & (s > 0) & z.notna() & z_prev.notna()

    entries_raw = cross_in & valid & not_midnight
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    max_hold = 96

    z_vals = z.values
    entries_raw_vals = entries_raw.values
    not_midnight_vals = not_midnight

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            zi = z_vals[i]
            exit_cond = (not np.isnan(zi) and zi >= 0) or (bars_held >= max_hold)
            if exit_cond:
                if not_midnight_vals[i]:
                    exits.iloc[i] = True
                    in_position = False
                else:
                    # posponer al siguiente cierre operable (no 00:00)
                    j = i + 1
                    while j < n and not not_midnight_vals[j]:
                        j += 1
                    if j < n:
                        exits.iloc[j] = True
                        # bloquear nuevas entradas hasta esa salida
                        for k2 in range(i + 1, j + 1):
                            entries.iloc[k2] = False
                        in_position = False
                        bars_held = 0
                    # si no hay barra operable siguiente, se mantiene abierta

    return entries, exits