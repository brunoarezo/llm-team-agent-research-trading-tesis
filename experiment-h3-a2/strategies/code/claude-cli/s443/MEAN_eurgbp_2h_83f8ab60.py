import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 0.75, "float"),
    "max_hold": (10, 100, "int"),
}


def indicators(df, z_window, z_entry, z_exit, max_hold):
    close = df["close"]

    m = close.rolling(window=z_window, min_periods=z_window).mean()
    s = close.rolling(window=z_window, min_periods=z_window).std(ddof=0)

    z = (close - m) / s.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["ma"] = m
    out["std"] = s
    out["zscore"] = z
    return out


def generate_signals(df, z_window, z_entry, z_exit, max_hold):
    close = df["close"]

    m = close.rolling(window=z_window, min_periods=z_window).mean()
    s = close.rolling(window=z_window, min_periods=z_window).std(ddof=0)
    z = (close - m) / s.replace(0.0, np.nan)

    valid = s > 0

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    z_vals = z.values
    valid_vals = valid.values
    n = len(df)

    for i in range(n):
        zi = z_vals[i]
        vi = valid_vals[i]

        if not in_position:
            if vi and not np.isnan(zi) and zi <= -z_entry:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            revert = (not np.isnan(zi)) and (zi >= -z_exit)
            timed_out = bars_held >= max_hold
            if revert or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits