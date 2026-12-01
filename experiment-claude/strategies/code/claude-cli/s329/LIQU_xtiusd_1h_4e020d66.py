import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (1.0, 3.0, "float"),
    "n": (60, 300, "int"),
    "p": (75.0, 98.0, "float"),
    "h": (2, 15, "int"),
}


def indicators(df, k, n, p, h):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    rng = high - low
    rng_safe = rng.replace(0, np.nan)

    close_pos = (close - low) / rng_safe

    ret = close.pct_change()
    ret_std = ret.rolling(window=n, min_periods=n).std()

    vol_pctile = volume.rolling(window=n, min_periods=n).apply(
        lambda x: (x[:-1] < x[-1]).mean() * 100.0, raw=True
    )

    mid_range = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["close_pos"] = close_pos
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["vol_pctile"] = vol_pctile
    out["mid_range"] = mid_range
    return out


def generate_signals(df, k, n, p, h):
    ind = indicators(df, k, n, p, h)

    close = df["close"]

    cond_close_pos = ind["close_pos"] < 0.3
    cond_ret = ind["ret"] < (-k * ind["ret_std"])
    cond_vol = ind["vol_pctile"] > p

    entries = (cond_close_pos & cond_ret & cond_vol).fillna(False)

    n_bars = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    mid_arr = ind["mid_range"].to_numpy()
    close_arr = close.to_numpy()

    for i in entry_idx:
        target_mid = mid_arr[i]
        end = min(i + h, n_bars - 1)
        exit_pos = None
        for j in range(i + 1, end + 1):
            if not np.isnan(target_mid) and close_arr[j] > target_mid:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = end
        exits.iloc[exit_pos] = True

    return entries, exits