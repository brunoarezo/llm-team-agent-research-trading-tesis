import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_bars": (4, 20, "int"),
    "caida_min": (0.03, 0.15, "float"),
    "rng_mult": (1.2, 4.0, "float"),
    "ult_n": (10, 60, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, k_bars, caida_min, rng_mult, ult_n, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    caida = close / close.shift(k_bars) - 1.0

    rng_rel = (high - low) / close
    rng_rel_median = rng_rel.rolling(ult_n).median().shift(1)

    vol_prev = volume.shift(1)

    ma_k = close.rolling(k_bars).mean()

    out = pd.DataFrame(index=df.index)
    out["caida"] = caida
    out["rng_rel"] = rng_rel
    out["rng_rel_median_prev"] = rng_rel_median
    out["volume"] = volume
    out["volume_prev"] = vol_prev
    out["ma_k"] = ma_k
    return out


def generate_signals(df, k_bars, caida_min, rng_mult, ult_n, hold_bars):
    ind = indicators(df, k_bars, caida_min, rng_mult, ult_n, hold_bars)
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    cond_a = ind["caida"] < -caida_min
    cond_b = ind["rng_rel"] > (rng_mult * ind["rng_rel_median_prev"])
    cond_c = volume < ind["volume_prev"]
    cond_d = close > low

    raw_signal = cond_a & cond_b & cond_c & cond_d
    raw_signal = raw_signal.fillna(False)

    entries = raw_signal.shift(1)
    entries = entries.fillna(False).astype(bool)

    n = len(df)
    exit_arr = np.zeros(n, dtype=bool)
    ma_vals = ind["ma_k"].to_numpy()
    close_vals = close.to_numpy()
    entry_arr = entries.to_numpy()

    entry_idx = np.where(entry_arr)[0]
    for idx in entry_idx:
        ma_at_entry = ma_vals[idx]
        target = min(idx + hold_bars, n - 1)
        exited = False
        if not np.isnan(ma_at_entry):
            for j in range(idx + 1, target + 1):
                if close_vals[j] >= ma_at_entry:
                    exit_arr[j] = True
                    exited = True
                    break
        if not exited:
            exit_arr[target] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits