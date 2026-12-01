import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "z_in": (1.0, 3.0, "float"),
    "drop_n": (2, 10, "int"),
    "hold_max": (5, 60, "int"),
    "stop_k": (0.5, 3.0, "float"),
}


def indicators(df, vol_n, z_in, drop_n, hold_max, stop_k):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    sigma = log_ret.rolling(window=vol_n, min_periods=vol_n).std()
    drop_sum = log_ret.rolling(window=drop_n, min_periods=drop_n).sum()
    sigma_median = sigma.rolling(window=250, min_periods=250).median()

    zscore = pd.Series(
        np.where(sigma > 0, log_ret / sigma.replace(0, np.nan), np.nan),
        index=df.index,
    )
    sigma_ratio = pd.Series(
        np.where(sigma_median > 0, sigma / sigma_median.replace(0, np.nan), np.nan),
        index=df.index,
    )

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "sigma": sigma,
            "drop_sum": drop_sum,
            "sigma_median": sigma_median,
            "zscore": zscore,
            "sigma_ratio": sigma_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_n, z_in, drop_n, hold_max, stop_k):
    ind = indicators(df, vol_n, z_in, drop_n, hold_max, stop_k)

    log_ret = ind["log_ret"].to_numpy()
    sigma = ind["sigma"].to_numpy()
    drop_sum = ind["drop_sum"].to_numpy()
    sigma_median = ind["sigma_median"].to_numpy()

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()

    n = len(df)

    raw_entry = np.zeros(n, dtype=bool)
    for i in range(n):
        if np.isnan(sigma[i]) or np.isnan(drop_sum[i]) or np.isnan(sigma_median[i]):
            continue
        if sigma[i] <= 0:
            continue
        if (
            log_ret[i] < -z_in * sigma[i]
            and drop_sum[i] < 0
            and sigma[i] > sigma_median[i]
        ):
            raw_entry[i] = True

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    ref_close = np.nan
    stop_level = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False
            if close[i] > ref_close:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True
            elif close[i] < stop_level:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                bars_held = 0
                continue

        if (not in_position) and i > 0 and raw_entry[i - 1]:
            entries[i] = True
            in_position = True
            ref_close = close[i - 1]
            stop_level = low[i - 1] - stop_k * sigma[i - 1]
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits