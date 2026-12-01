import pandas as pd
import numpy as np

PARAM_SPACE = {
    "comp_n": (3, 20, "int"),
    "pct": (10.0, 40.0, "float"),
    "ma_n": (10, 100, "int"),
    "window": (100, 400, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, comp_n, pct, ma_n, window, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    range_pct = (high - low) / close
    comp = range_pct.rolling(comp_n).mean()

    comp_pctile = comp.rolling(window).apply(
        lambda x: (x[-1] > x).sum() / len(x) * 100.0, raw=True
    )
    comp_median = comp.rolling(window).median()

    ma = close.rolling(ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["range_pct"] = range_pct
    out["comp"] = comp
    out["comp_pctile"] = comp_pctile
    out["comp_median"] = comp_median
    out["ma"] = ma
    return out


def generate_signals(df, comp_n, pct, ma_n, window, hold_max):
    ind = indicators(df, comp_n, pct, ma_n, window, hold_max)
    close = df["close"]

    comp = ind["comp"]
    comp_pctile = ind["comp_pctile"]
    comp_median = ind["comp_median"]
    ma = ind["ma"]

    comp_prev = comp.shift(1)
    pctile_prev = comp_pctile.shift(1)
    median_prev = comp_median.shift(1)
    close_prev = close.shift(1)
    ma_prev = ma.shift(1)

    entries = (pctile_prev <= pct) & (close_prev > ma_prev)
    entries = entries.fillna(False)

    vol_normalized = (comp_prev > median_prev).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entries_vals = entries.to_numpy()
    vol_norm_vals = vol_normalized.to_numpy()
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if vol_norm_vals[i] or bars_held >= hold_max:
                exits_vals[i] = True
                in_position = False
                bars_held = 0
                continue
        if not in_position and entries_vals[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits