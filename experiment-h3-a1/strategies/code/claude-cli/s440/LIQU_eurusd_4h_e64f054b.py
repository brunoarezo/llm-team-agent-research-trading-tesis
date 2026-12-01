import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_k": (0.5, 3.0, "float"),
    "vol_mult": (0.8, 2.5, "float"),
    "atr_n": (10, 120, "int"),
    "max_hold": (2, 15, "int"),
}


def indicators(df, drop_k, vol_mult, atr_n, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_return = close - prev_close

    vol_mean = volume.rolling(atr_n, min_periods=atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["atr"] = atr
    out["drop_threshold"] = -drop_k * atr
    out["volume"] = volume
    out["vol_mean"] = vol_mean
    out["vol_threshold"] = vol_mult * vol_mean
    out["pre_shock_close"] = prev_close
    return out


def generate_signals(df, drop_k, vol_mult, atr_n, max_hold):
    close = df["close"]
    ind = indicators(df, drop_k, vol_mult, atr_n, max_hold)

    is_drop = ind["bar_return"] < ind["drop_threshold"]
    is_busy = ind["volume"] > ind["vol_threshold"]

    valid = ind["atr"].notna() & ind["vol_mean"].notna()

    entries = (is_drop & is_busy & valid).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())

    close_vals = close.to_numpy()
    pre_shock_vals = ind["pre_shock_close"].to_numpy()

    for idx in entry_idx:
        target = pre_shock_vals[idx]
        if np.isnan(target):
            continue
        start = idx + 1
        end = min(idx + max_hold, n - 1)
        if start > end:
            continue
        exit_pos = None
        for j in range(start, end + 1):
            if close_vals[j] >= target:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = end
        exits.iloc[exit_pos] = True

    return entries, exits