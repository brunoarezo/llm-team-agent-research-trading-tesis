import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "median_n": (10, 150, "int"),
    "band_abs": (0.5, 4.0, "float"),
    "hold_max": (5, 120, "int"),
}


def indicators(df_a, df_b, median_n, band_abs, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    rolling_median = log_ratio.rolling(window=median_n, min_periods=median_n).median()
    abs_dev = (log_ratio - rolling_median).abs()
    mad = abs_dev.rolling(window=median_n, min_periods=median_n).median()

    upper_band = rolling_median + band_abs * mad
    lower_band = rolling_median - band_abs * mad

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["rolling_median"] = rolling_median
    out["mad"] = mad
    out["upper_band"] = upper_band
    out["lower_band"] = lower_band
    return out


def generate_signals(df_a, df_b, median_n, band_abs, hold_max):
    ind = indicators(df_a, df_b, median_n, band_abs, hold_max)

    index = ind.index
    n = len(index)

    lr = ind["log_ratio"].values
    med = ind["rolling_median"].values
    low = ind["lower_band"].values
    up = ind["upper_band"].values
    valid = ind["rolling_median"].notna().values & ind["lower_band"].notna().values & ind["upper_band"].notna().values

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_position = 0

    for i in range(n):
        if not valid[i]:
            continue

        if position == 0:
            if lr[i] < low[i]:
                position = 1
                bars_in_position = 0
                el[i] = True
            elif lr[i] > up[i]:
                position = -1
                bars_in_position = 0
                es[i] = True

        elif position == 1:
            bars_in_position += 1
            if lr[i] >= med[i] or bars_in_position >= hold_max:
                xl[i] = True
                position = 0
                bars_in_position = 0

        elif position == -1:
            bars_in_position += 1
            if lr[i] <= med[i] or bars_in_position >= hold_max:
                xs[i] = True
                position = 0
                bars_in_position = 0

    entries_long = pd.Series(el, index=index)
    exits_long = pd.Series(xl, index=index)
    entries_short = pd.Series(es, index=index)
    exits_short = pd.Series(xs, index=index)

    return entries_long, exits_long, entries_short, exits_short