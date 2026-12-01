import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (100, 300, "int"),
    "z": (1.0, 3.0, "float"),
    "L": (250, 750, "int"),
    "H": (5, 25, "int"),
    "g": (1.5, 5.0, "float"),
}


def indicators(df, N, z, L, H, g):
    close = df["close"]
    log_return = np.log(close / close.shift(1))
    vol_ref = log_return.rolling(window=N, min_periods=N).std().shift(1)
    sma_trend = close.rolling(window=L, min_periods=L).mean()
    r_over_vol = log_return / vol_ref
    entry_threshold = -z * vol_ref

    out = pd.DataFrame(
        {
            "log_return": log_return,
            "vol_ref": vol_ref,
            "sma_trend": sma_trend,
            "r_over_vol": r_over_vol,
            "entry_threshold": entry_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, N, z, L, H, g):
    ind = indicators(df, N, z, L, H, g)
    close = df["close"].values
    log_return = ind["log_return"].values
    vol_ref = ind["vol_ref"].values
    sma_trend = ind["sma_trend"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    target_level = np.nan
    stop_level = np.nan

    for t in range(1, n):
        if in_position:
            bars_since_entry = t - entry_idx
            if (
                close[t] > target_level
                or close[t] < stop_level
                or bars_since_entry >= H
            ):
                exits[t] = True
                in_position = False
            continue

        if np.isnan(vol_ref[t]) or np.isnan(sma_trend[t]) or np.isnan(log_return[t]):
            continue

        if log_return[t] < -z * vol_ref[t] and close[t] > sma_trend[t]:
            entries[t] = True
            in_position = True
            entry_idx = t
            target_level = close[t - 1]
            stop_level = close[t] - g * vol_ref[t]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s