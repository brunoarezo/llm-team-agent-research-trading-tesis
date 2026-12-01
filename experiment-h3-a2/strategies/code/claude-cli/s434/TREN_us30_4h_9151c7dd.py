import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "look_bars": (8, 70, "int"),
    "vol_bars": (40, 200, "int"),
    "z_in": (0.1, 1.2, "float"),
    "hold_bars": (8, 100, "int"),
}


def indicators(df, look_bars, vol_bars, z_in, hold_bars):
    close = df["close"]

    log_close = np.log(close)
    r = log_close - log_close.shift(look_bars)

    bar_ret = log_close - log_close.shift(1)
    sigma_bar = bar_ret.rolling(window=vol_bars, min_periods=vol_bars).std()
    sigma = sigma_bar * math.sqrt(look_bars)

    z = r / sigma.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["sigma"] = sigma
    out["z"] = z
    return out


def generate_signals(df, look_bars, vol_bars, z_in, hold_bars):
    ind = indicators(df, look_bars, vol_bars, z_in, hold_bars)
    z = ind["z"]

    raw_entry = (z > z_in) & z.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    raw_entry_arr = raw_entry.to_numpy()

    for i in range(n):
        if in_position:
            bars_held += 1
            if bars_held >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                # allow re-entry on the same bar the position closes if signal still valid
                if raw_entry_arr[i]:
                    entries.iloc[i] = True
                    in_position = True
                    bars_held = 0
            continue

        if raw_entry_arr[i]:
            entries.iloc[i] = True
            in_position = True
            bars_held = 0

    return entries, exits