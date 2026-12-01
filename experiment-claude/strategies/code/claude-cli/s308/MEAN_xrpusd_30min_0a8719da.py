import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "k_entrada": (1.0, 4.0, "float"),
    "k_rango": (1.0, 3.0, "float"),
    "hold_max": (10, 80, "int"),
    "stop_k": (2.0, 8.0, "float"),
}


def indicators(df, vol_n, k_entrada, k_rango, hold_max, stop_k):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close / close.shift(1) - 1

    sigma = ret.rolling(vol_n).std()
    sigma_shifted = sigma.shift(1)

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    tr_mean = true_range.rolling(vol_n).mean()
    tr_mean_shifted = tr_mean.shift(1)

    pre_drop_high = high.shift(1).rolling(hold_max).max()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sigma"] = sigma_shifted
    out["true_range"] = true_range
    out["tr_mean"] = tr_mean_shifted
    out["pre_drop_high"] = pre_drop_high

    return out


def generate_signals(df, vol_n, k_entrada, k_rango, hold_max, stop_k):
    ind = indicators(df, vol_n, k_entrada, k_rango, hold_max, stop_k)
    close = df["close"]

    ret = ind["ret"]
    sigma = ind["sigma"]
    true_range = ind["true_range"]
    tr_mean = ind["tr_mean"]
    pre_drop_high = ind["pre_drop_high"]

    valid = sigma.notna() & tr_mean.notna() & (sigma > 0) & (tr_mean > 0)

    entry_cond = (ret <= -k_entrada * sigma) & (true_range >= k_rango * tr_mean) & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_sigma = np.nan
    target_level = np.nan

    close_vals = close.values
    entry_cond_vals = entry_cond.values
    pre_drop_high_vals = pre_drop_high.values
    sigma_vals = sigma.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            cum_ret = close_vals[i] / entry_price - 1

            recovered = (
                not np.isnan(target_level) and close_vals[i] >= target_level
            )
            timed_out = bars_held >= hold_max
            stopped_out = (
                not np.isnan(entry_sigma)
                and entry_sigma > 0
                and cum_ret <= -stop_k * entry_sigma
            )

            if recovered or timed_out or stopped_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_sigma = np.nan
                target_level = np.nan
        else:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                entry_sigma = sigma_vals[i]
                target_level = pre_drop_high_vals[i]

    return entries, exits