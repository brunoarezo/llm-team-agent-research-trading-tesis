import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (2, 8, "int"),
    "n": (10, 60, "int"),
    "vol_pct": (10.0, 40.0, "float"),
    "spike_mult": (1.5, 3.0, "float"),
    "h": (4, 24, "int"),
}


def indicators(df, k, n, vol_pct, spike_mult, h):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    bars_per_day = 12
    window = n * bars_per_day

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    vol_median_k = volume.rolling(k).median()
    atr_k = tr.rolling(k).mean()

    vol_median_n = volume.rolling(window).median()
    vol_low_threshold = volume.rolling(window).quantile(vol_pct / 100.0)
    atr_mean_n = tr.rolling(window).mean()

    out = pd.DataFrame(index=df.index)
    out["vol_median_k"] = vol_median_k
    out["atr_k"] = atr_k
    out["vol_low_threshold"] = vol_low_threshold
    out["atr_mean_n"] = atr_mean_n
    out["vol_median_n"] = vol_median_n
    out["spike_threshold"] = spike_mult * vol_median_n
    return out


def generate_signals(df, k, n, vol_pct, spike_mult, h):
    ind = indicators(df, k, n, vol_pct, spike_mult, h)

    volume = df["volume"]

    entry_cond1 = ind["vol_median_k"] < ind["vol_low_threshold"]
    entry_cond2 = ind["atr_k"] < ind["atr_mean_n"]

    valid = (
        ind["vol_median_k"].notna()
        & ind["atr_k"].notna()
        & ind["vol_low_threshold"].notna()
        & ind["atr_mean_n"].notna()
    )

    entries = entry_cond1 & entry_cond2 & valid
    entries = entries.fillna(False)

    n_bars = len(df)
    exit_arr = np.zeros(n_bars, dtype=bool)

    entry_idx = np.flatnonzero(entries.to_numpy())
    vol_spike = (volume > ind["spike_threshold"]).fillna(False).to_numpy()

    for i in entry_idx:
        target_time_exit = min(i + h, n_bars - 1)
        exit_pos = target_time_exit
        for j in range(i + 1, min(i + h, n_bars - 1) + 1):
            if vol_spike[j]:
                exit_pos = j
                break
        exit_arr[exit_pos] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits