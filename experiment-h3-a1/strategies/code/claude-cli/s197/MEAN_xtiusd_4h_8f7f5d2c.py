import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 60, "int"),
    "n_v": (10, 60, "int"),
    "z_in": (1.0, 3.5, "float"),
    "z_out": (0.0, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n, n_v, z_in, z_out, hold_max):
    close = df["close"]
    volume = df["volume"]

    m = close.rolling(n).mean()
    sd = close.rolling(n).std()
    z = (close - m) / sd.replace(0, np.nan)

    v = volume.rolling(n_v).mean()
    v_corto = volume.rolling(3).mean()

    prev_low = df["low"].shift(1)

    out = pd.DataFrame(index=df.index)
    out["m"] = m
    out["sd"] = sd
    out["z"] = z
    out["v"] = v
    out["v_corto"] = v_corto
    out["prev_low"] = prev_low
    return out


def generate_signals(df, n, n_v, z_in, z_out, hold_max):
    ind = indicators(df, n, n_v, z_in, z_out, hold_max)
    close = df["close"]

    z = ind["z"]
    v = ind["v"]
    v_corto = ind["v_corto"]
    prev_low = ind["prev_low"]

    valid = z.notna() & v.notna() & v_corto.notna() & prev_low.notna()

    long_condition = (
        (z < -z_in)
        & (v_corto < v)
        & (close > prev_low)
        & valid
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    z_vals = z.values
    cond_vals = long_condition.values
    n_bars = len(df)

    entries_arr = np.zeros(n_bars, dtype=bool)
    exits_arr = np.zeros(n_bars, dtype=bool)

    for i in range(n_bars):
        if not in_position:
            if cond_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            zi = z_vals[i]
            reverted = (not np.isnan(zi)) and (zi >= -z_out)
            timed_out = bars_in_trade >= hold_max
            if reverted or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits