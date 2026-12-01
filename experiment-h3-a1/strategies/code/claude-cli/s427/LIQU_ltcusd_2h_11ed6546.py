import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (15, 60, "int"),
    "drop_sigma": (1.5, 3.5, "float"),
    "close_pos_max": (0.15, 0.45, "float"),
    "target_atr": (0.5, 2.5, "float"),
    "max_hold": (4, 15, "int"),
}


def indicators(df, lookback, drop_sigma, close_pos_max, target_atr, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()
    ret_std = ret.rolling(lookback).std()

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    vol_median = volume.rolling(lookback).median()

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    drop_threshold = -drop_sigma * ret_std

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["close_pos"] = close_pos
    out["volume_median"] = vol_median
    out["atr"] = atr
    out["drop_threshold"] = drop_threshold
    return out


def generate_signals(df, lookback, drop_sigma, close_pos_max, target_atr, max_hold):
    close = df["close"]
    ind = indicators(df, lookback, drop_sigma, close_pos_max, target_atr, max_hold)

    ret = ind["ret"]
    ret_std = ind["ret_std"]
    close_pos = ind["close_pos"]
    vol_median = ind["volume_median"]
    atr = ind["atr"]
    drop_threshold = ind["drop_threshold"]
    volume = df["volume"]

    forced_sell_bar = (
        (ret <= drop_threshold)
        & (close_pos <= close_pos_max)
        & (volume > 2.0 * vol_median)
        & ret_std.notna()
        & vol_median.notna()
        & close_pos.notna()
    )

    entries = forced_sell_bar.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    atr_vals = atr.to_numpy()

    for i in entry_idx:
        entry_price = close_vals[i]
        entry_atr = atr_vals[i]
        if not np.isfinite(entry_atr):
            continue
        target_price = entry_price + target_atr * entry_atr

        exit_j = None
        last_j = min(i + max_hold, n - 1)
        for j in range(i + 1, last_j + 1):
            if close_vals[j] > target_price:
                exit_j = j
                break
        if exit_j is None:
            exit_j = last_j

        if exit_j > i:
            exits.iloc[exit_j] = True

    return entries, exits