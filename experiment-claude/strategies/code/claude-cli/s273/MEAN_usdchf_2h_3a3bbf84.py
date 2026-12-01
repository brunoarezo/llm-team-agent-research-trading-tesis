import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "k": (1.0, 3.5, "float"),
    "mult_rango": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n, k, mult_rango, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(n, min_periods=n).mean()
    std = close.rolling(n, min_periods=n).std()
    lower_band = sma - k * std

    rng = high - low
    median_range = rng.rolling(n, min_periods=n).median()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["lower_band"] = lower_band
    out["range"] = rng
    out["median_range"] = median_range
    return out


def generate_signals(df, n, k, mult_rango, hold_max):
    ind = indicators(df, n, k, mult_rango, hold_max)

    close = df["close"].to_numpy()
    sma = ind["sma"].to_numpy()
    lower_band = ind["lower_band"].to_numpy()
    rng = ind["range"].to_numpy()
    median_range = ind["median_range"].to_numpy()

    length = len(df)
    entries = np.zeros(length, dtype=bool)
    exits = np.zeros(length, dtype=bool)

    in_position = False
    bars_held = 0

    for t in range(1, length):
        if not in_position:
            lb_prev = lower_band[t - 1]
            mr_prev = median_range[t - 1]

            if not np.isnan(lb_prev) and not np.isnan(mr_prev):
                cond1 = close[t - 1] < lb_prev
                cond2 = close[t] > lb_prev
                cond3 = rng[t - 1] > mult_rango * mr_prev

                if cond1 and cond2 and cond3:
                    entries[t] = True
                    in_position = True
                    bars_held = 0
                    continue
        else:
            bars_held += 1
            sma_t = sma[t]
            exit_mean = (not np.isnan(sma_t)) and (close[t] >= sma_t)
            exit_time = bars_held >= hold_max

            if exit_mean or exit_time:
                exits[t] = True
                in_position = False
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s