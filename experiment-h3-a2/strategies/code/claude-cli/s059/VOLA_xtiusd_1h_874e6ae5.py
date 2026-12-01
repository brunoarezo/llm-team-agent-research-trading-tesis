import pandas as pd
import numpy as np

PARAM_SPACE = {
    "std_n": (10, 60, "int"),
    "ret_k": (1.0, 3.5, "float"),
    "vol_n": (10, 60, "int"),
    "hold_bars": (2, 24, "int"),
    "tp_k": (0.3, 2.0, "float"),
}


def indicators(df, std_n, ret_k, vol_n, hold_bars, tp_k):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()
    ret_std = ret.rolling(std_n, min_periods=std_n).std()

    vol_median = volume.rolling(vol_n, min_periods=vol_n).median()

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["vol_median"] = vol_median
    out["close_pos"] = close_pos
    out["capitulation_threshold"] = -ret_k * ret_std
    return out


def generate_signals(df, std_n, ret_k, vol_n, hold_bars, tp_k):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()
    ret_std = ret.rolling(std_n, min_periods=std_n).std()
    vol_median = volume.rolling(vol_n, min_periods=vol_n).median()

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    cond_drop = ret < (-ret_k * ret_std)
    cond_low_activity = volume < vol_median
    cond_lower_third = close_pos <= (1.0 / 3.0)

    valid = ret_std.notna() & vol_median.notna() & bar_range.notna()

    entries = cond_drop & cond_low_activity & cond_lower_third & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    ret_std_vals = ret_std.to_numpy()

    for i in entry_idx:
        entry_close = close_vals[i]
        threshold_std = ret_std_vals[i]
        if np.isnan(threshold_std):
            continue
        tp_level = entry_close * (1.0 + tp_k * threshold_std)

        max_j = min(i + hold_bars, n - 1)
        exit_j = max_j
        for j in range(i + 1, max_j + 1):
            if close_vals[j] >= tp_level:
                exit_j = j
                break
        exits.iloc[exit_j] = True

    return entries, exits