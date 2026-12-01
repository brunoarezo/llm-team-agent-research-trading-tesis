import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_window": (10, 60, "int"),
    "vol_pct": (20, 60, "float"),
    "exit_pct": (55, 85, "float"),
    "hold_max": (10, 100, "int"),
}


def _realized_vol(df, vol_window):
    log_ret = np.log(df["close"] / df["close"].shift(1))
    rv = log_ret.rolling(window=vol_window, min_periods=vol_window).std()
    return rv


def _rolling_percentile(series, lookback):
    # Percentile rank (0-100) of the current (last) value of `series`
    # within the trailing `lookback` window, using only past/current data.
    arr = series.to_numpy(dtype=float)
    n = len(arr)
    out = np.full(n, np.nan)
    for i in range(n):
        if np.isnan(arr[i]):
            continue
        start = max(0, i - lookback + 1)
        window = arr[start:i + 1]
        window = window[~np.isnan(window)]
        if window.size == 0:
            continue
        current = arr[i]
        rank = np.sum(window <= current) / window.size * 100.0
        out[i] = rank
    return pd.Series(out, index=series.index)


def indicators(df, vol_window, vol_pct, exit_pct, hold_max):
    rv = _realized_vol(df, vol_window)
    rv_pct = _rolling_percentile(rv, 250)

    out = pd.DataFrame(index=df.index)
    out["rv"] = rv
    out["rv_pct"] = rv_pct
    return out


def generate_signals(df, vol_window, vol_pct, exit_pct, hold_max):
    ind = indicators(df, vol_window, vol_pct, exit_pct, hold_max)
    rv_pct = ind["rv_pct"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    rv_pct_vals = rv_pct.to_numpy()

    for i in range(n):
        val = rv_pct_vals[i]
        valid = not np.isnan(val)

        if in_position:
            bars_held += 1
            should_exit = False
            if valid and val > exit_pct:
                should_exit = True
            if bars_held >= hold_max:
                should_exit = True
            if should_exit:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if valid and val < vol_pct:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits