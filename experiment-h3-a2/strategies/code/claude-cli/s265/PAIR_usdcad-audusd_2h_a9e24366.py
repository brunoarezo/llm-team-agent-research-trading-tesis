import numpy as np
import pandas as pd

PARAM_SPACE = {
    "anchor_n": (80, 400, "int"),
    "z_entry": (1.2, 3.0, "float"),
    "z_exit": (0.2, 1.2, "float"),
    "compress_n": (100, 400, "int"),
    "hold_max": (20, 200, "int"),
}


def indicators(df_a, df_b, anchor_n, z_entry, z_exit, compress_n, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    cad_long = 1.0 / close_a
    aud = close_b

    la = np.log(cad_long)
    lb = np.log(aud)

    s = la - lb
    mu = s.rolling(anchor_n).mean()
    sd = s.rolling(anchor_n).std()

    z = (s - mu) / sd
    z = z.shift(1)

    sd_shift = sd.shift(1)
    sd_median = sd_shift.rolling(compress_n).median()
    compressed = sd_shift <= sd_median

    out = pd.DataFrame(index=df_a.index)
    out["cad_long"] = cad_long
    out["aud"] = aud
    out["log_spread"] = s
    out["mu"] = mu
    out["sd"] = sd
    out["z"] = z
    out["sd_shift"] = sd_shift
    out["sd_median"] = sd_median
    out["compressed"] = compressed

    return out


def generate_signals(df_a, df_b, anchor_n, z_entry, z_exit, compress_n, hold_max):
    ind = indicators(df_a, df_b, anchor_n, z_entry, z_exit, compress_n, hold_max)

    z = ind["z"]
    compressed = ind["compressed"].fillna(False)

    valid = z.notna()

    cheap = valid & compressed & (z <= -z_entry)
    expensive = valid & compressed & (z >= z_entry)

    close_cond = valid & (z.abs() <= z_exit)

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_trade = 0

    cheap_arr = cheap.to_numpy()
    expensive_arr = expensive.to_numpy()
    close_arr = close_cond.to_numpy()

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if cheap_arr[i]:
                position = 1
                bars_in_trade = 0
                el[i] = True
            elif expensive_arr[i]:
                position = -1
                bars_in_trade = 0
                es[i] = True
        elif position == 1:
            bars_in_trade += 1
            if close_arr[i] or bars_in_trade >= hold_max:
                position = 0
                bars_in_trade = 0
                xl[i] = True
        elif position == -1:
            bars_in_trade += 1
            if close_arr[i] or bars_in_trade >= hold_max:
                position = 0
                bars_in_trade = 0
                xs[i] = True

    entries_long = pd.Series(el, index=z.index)
    exits_long = pd.Series(xl, index=z.index)
    entries_short = pd.Series(es, index=z.index)
    exits_short = pd.Series(xs, index=z.index)

    return entries_long, exits_long, entries_short, exits_short