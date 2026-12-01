import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_v": (5, 30, "int"),
    "n_p": (30, 150, "int"),
    "p_v": (5.0, 30.0, "float"),
    "n_ma": (10, 80, "int"),
    "hold_max": (10, 90, "int"),
}


def indicators(df, n_v, n_p, p_v, n_ma, hold_max):
    close = df["close"]

    ret = close.pct_change()
    vol = ret.rolling(n_v).std()

    low_thr = vol.rolling(n_p).quantile(p_v / 100.0)
    high_thr = vol.rolling(n_p).quantile(1.0 - p_v / 100.0)

    ma = close.rolling(n_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["vol"] = vol
    out["low_thr"] = low_thr
    out["high_thr"] = high_thr
    out["ma"] = ma
    out["above_ma"] = (close > ma).astype(float)
    out["compressed"] = (vol < low_thr).astype(float)
    out["expanded"] = (vol > high_thr).astype(float)

    return out


def generate_signals(df, n_v, n_p, p_v, n_ma, hold_max):
    close = df["close"]
    ind = indicators(df, n_v, n_p, p_v, n_ma, hold_max)

    compressed = ind["compressed"] > 0.5
    expanded = ind["expanded"] > 0.5
    above_ma = ind["above_ma"] > 0.5
    below_ma = ~above_ma

    valid = ind["vol"].notna() & ind["low_thr"].notna() & ind["high_thr"].notna() & ind["ma"].notna()

    entry_cond = compressed & above_ma & valid
    exit_signal_cond = (expanded | below_ma) & valid

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_arr = entry_cond.to_numpy()
    exit_arr = exit_signal_cond.to_numpy()

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exit_arr[i] or bars_in_trade >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits