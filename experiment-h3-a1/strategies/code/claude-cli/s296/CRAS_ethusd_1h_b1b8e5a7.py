import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_win": (10, 40, "int"),
    "k_sigma": (1.0, 4.0, "float"),
    "range_k": (1.2, 3.5, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, vol_win, k_sigma, range_k, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    volume = df["volume"]

    ret = close.pct_change()

    ret_std = ret.rolling(vol_win, min_periods=vol_win).std().shift(1)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(vol_win, min_periods=vol_win).mean().shift(1)

    bar_range = high - low
    range_ratio = bar_range / atr.replace(0, np.nan)

    vol_max10 = volume.shift(1).rolling(10, min_periods=10).max()
    vol_ratio = volume / vol_max10.replace(0, np.nan)

    close_pos = (close - low) / bar_range.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["ret_z"] = ret / ret_std.replace(0, np.nan)
    out["atr"] = atr
    out["range_ratio"] = range_ratio
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["capitulation_open"] = open_
    return out


def generate_signals(df, vol_win, k_sigma, range_k, hold_bars):
    ind = indicators(df, vol_win, k_sigma, range_k, hold_bars)

    cond_ret = ind["ret"] < -k_sigma * ind["ret_std"]
    cond_range = ind["range_ratio"] > range_k
    cond_vol = ind["vol_ratio"] > 1.0
    cond_close_pos = ind["close_pos"] < (1.0 / 3.0)

    capitulation = cond_ret & cond_range & cond_vol & cond_close_pos
    capitulation = capitulation.fillna(False)

    entries = capitulation.copy()

    n = len(df)
    exits = pd.Series(False, index=df.index)
    open_ = df["open"]
    close = df["close"]

    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        capit_open = open_.iloc[i]
        exit_i = min(i + hold_bars, n - 1)
        for j in range(i + 1, n):
            if close.iloc[j] > capit_open:
                exit_i = j
                break
            if j >= i + hold_bars:
                exit_i = j
                break
        exits.iloc[exit_i] = True

    return entries, exits