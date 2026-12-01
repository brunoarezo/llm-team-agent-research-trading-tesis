import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (20, 120, "int"),
    "k": (0.8, 2.5, "float"),
    "m": (15, 80, "int"),
}


def indicators(df, n, k, m):
    close = df["close"]

    sma = close.rolling(n, min_periods=n).mean()
    std = close.rolling(n, min_periods=n).std(ddof=0)

    lower_band = sma - k * std
    stop_band = sma - 3 * k * std

    std_safe = std.replace(0, np.nan)
    dist_sigma = (close - sma) / std_safe

    return pd.DataFrame(
        {
            "sma": sma,
            "std": std,
            "lower_band": lower_band,
            "stop_band": stop_band,
            "dist_sigma": dist_sigma,
        },
        index=df.index,
    )


def generate_signals(df, n, k, m):
    ind = indicators(df, n, k, m)

    close = df["close"].values
    low = df["low"].values
    sma = ind["sma"].values
    lower_band = ind["lower_band"].values
    stop_band = ind["stop_band"].values

    n_bars = len(df)
    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    in_position = False
    entry_idx = -1

    for i in range(n_bars):
        if np.isnan(sma[i]) or np.isnan(lower_band[i]) or np.isnan(stop_band[i]):
            continue

        if not in_position:
            entry_cond = (close[i] < lower_band[i]) and (close[i] > low[i])
            if entry_cond:
                entries[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            reversion = close[i] >= sma[i]
            stop_hit = close[i] < stop_band[i]
            time_exit = bars_held >= m

            if reversion or stop_hit or time_exit:
                exits[i] = True
                in_position = False
                entry_idx = -1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits