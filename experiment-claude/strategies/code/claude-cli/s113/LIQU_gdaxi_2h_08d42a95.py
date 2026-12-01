import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (2, 15, "int"),
    "vol_lb": (10, 60, "int"),
    "k": (0.5, 3.0, "float"),
    "act_max": (0.3, 1.2, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, n, vol_lb, k, act_max, hold_bars):
    close = df["close"]
    volume = df["volume"]

    ret1 = close.pct_change()
    r_n = close / close.shift(n) - 1.0
    sigma_t = ret1.rolling(vol_lb).std().shift(1)
    vol_avg = volume.shift(1).rolling(vol_lb).mean()
    vol_rel_t = volume / vol_avg
    threshold = -k * sigma_t * np.sqrt(n)
    close_ma = close.rolling(vol_lb).mean()

    out = pd.DataFrame(index=df.index)
    out["r_n"] = r_n
    out["sigma_t"] = sigma_t
    out["vol_rel_t"] = vol_rel_t
    out["threshold"] = threshold
    out["close_ma"] = close_ma
    return out


def generate_signals(df, n, vol_lb, k, act_max, hold_bars):
    ind = indicators(df, n, vol_lb, k, act_max, hold_bars)

    close = df["close"].to_numpy(dtype=float, copy=True)
    r_n = ind["r_n"].to_numpy(dtype=float, copy=True)
    vol_rel_t = ind["vol_rel_t"].to_numpy(dtype=float, copy=True)
    threshold = ind["threshold"].to_numpy(dtype=float, copy=True)
    close_ma = ind["close_ma"].to_numpy(dtype=float, copy=True)

    n_bars = len(df)
    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    valid = ~np.isnan(threshold) & ~np.isnan(vol_rel_t) & ~np.isnan(r_n)
    raw_entry = valid & (r_n <= threshold) & (vol_rel_t <= act_max)

    in_position = False
    entry_idx = -1
    for i in range(n_bars):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            cond_ma = (not np.isnan(close_ma[i])) and (close[i] >= close_ma[i])
            cond_hold = bars_held >= hold_bars
            if cond_ma or cond_hold:
                exits[i] = True
                in_position = False
                entry_idx = -1

    entries_s = pd.Series(entries, index=df.index, dtype=bool)
    exits_s = pd.Series(exits, index=df.index, dtype=bool)
    return entries_s, exits_s