import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mom_n": (10, 40, "int"),
    "frac_thr": (0.55, 0.75, "float"),
    "mom_thr": (0.2, 1.5, "float"),
    "ma_n": (20, 100, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, mom_n, frac_thr, mom_thr, ma_n, hold_max):
    close = df["close"]
    ret = close.pct_change()

    up_frac = (ret > 0).rolling(mom_n).mean()

    vol = ret.rolling(mom_n).std() * (mom_n ** 0.5)
    raw_mom = close / close.shift(mom_n) - 1
    mom = raw_mom / vol.replace(0, np.nan)

    ma = close.rolling(ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["up_frac"] = up_frac
    out["vol"] = vol
    out["raw_mom"] = raw_mom
    out["mom"] = mom
    out["ma"] = ma
    out["close_over_ma"] = close - ma
    return out


def generate_signals(df, mom_n, frac_thr, mom_thr, ma_n, hold_max):
    close = df["close"]
    ind = indicators(df, mom_n, frac_thr, mom_thr, ma_n, hold_max)

    up_frac = ind["up_frac"]
    mom = ind["mom"]
    ma = ind["ma"]

    long_cond = (up_frac > frac_thr) & (mom > mom_thr) & (close > ma)
    long_cond = long_cond.shift(1).fillna(False)

    exit_cond = (up_frac < 0.50) | (close < ma)
    exit_cond = exit_cond.shift(1).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    long_arr = long_cond.to_numpy()
    exit_arr = exit_cond.to_numpy()
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if long_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits