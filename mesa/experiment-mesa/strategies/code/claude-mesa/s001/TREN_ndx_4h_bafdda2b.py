import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "mom_len": (20, 60, "int"),
    "mom_thr": (0.0, 0.4, "float"),
    "atr_trail": (1.2, 2.2, "float"),
}


def indicators(df, mom_len, mom_thr, atr_trail):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret_mom = close / close.shift(mom_len) - 1.0

    vol_window = 250
    min_p = max(10, mom_len // 2)
    rolling_std = ret_mom.rolling(vol_window, min_periods=min_p).std()

    z = ret_mom / rolling_std.replace(0.0, np.nan)

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(20, min_periods=20).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_mom"] = ret_mom
    out["rolling_std"] = rolling_std
    out["z"] = z
    out["atr20"] = atr

    return out


def generate_signals(df, mom_len, mom_thr, atr_trail):
    close = df["close"]
    n = len(df)

    ind = indicators(df, mom_len, mom_thr, atr_trail)
    z = ind["z"]
    atr = ind["atr20"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_signal = (z > mom_thr) & z.notna()

    in_position = False
    running_max_close = -np.inf

    z_vals = entry_signal.values
    close_vals = close.values
    atr_vals = atr.values

    entries_vals = np.zeros(n, dtype=bool)
    exits_vals = np.zeros(n, dtype=bool)

    for t in range(n - 1):
        if not in_position:
            if z_vals[t]:
                entries_vals[t + 1] = True
                in_position = True
                running_max_close = close_vals[t]
        else:
            if close_vals[t] > running_max_close:
                running_max_close = close_vals[t]

            atr_t = atr_vals[t]
            if not np.isnan(atr_t):
                trail_level = running_max_close - atr_trail * atr_t
                if close_vals[t] <= trail_level:
                    exits_vals[t + 1] = True
                    in_position = False
                    running_max_close = -np.inf

    entries = pd.Series(entries_vals, index=df.index)
    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits