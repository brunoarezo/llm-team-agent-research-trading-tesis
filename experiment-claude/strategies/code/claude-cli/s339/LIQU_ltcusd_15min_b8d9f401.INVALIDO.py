import pandas as pd
import numpy as np

PARAM_SPACE = {
    "caida_pct": (0.5, 2.0, "float"),
    "vol_mult": (1.2, 3.0, "float"),
    "recovery_frac": (0.2, 0.6, "float"),
    "hold_bars": (4, 16, "int"),
}


def indicators(df, caida_pct, vol_mult, recovery_frac, hold_bars):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    bar_return = close / open_ - 1.0

    median_vol = volume.rolling(96, min_periods=20).median()
    vol_ratio = volume / median_vol

    bar_range = (high - low).replace(0, np.nan)
    recovery = (close - low) / bar_range
    recovery = recovery.fillna(0.0)

    is_weekend = df.index.dayofweek.isin([5, 6])

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["median_vol"] = median_vol
    out["vol_ratio"] = vol_ratio
    out["recovery"] = recovery
    out["is_weekend"] = is_weekend
    return out


def generate_signals(df, caida_pct, vol_mult, recovery_frac, hold_bars):
    ind = indicators(df, caida_pct, vol_mult, recovery_frac, hold_bars)

    open_ = df["open"]
    close = df["close"]

    umbral = -caida_pct / 100.0

    entries = (
        ind["is_weekend"]
        & (ind["bar_return"] < umbral)
        & (ind["vol_ratio"] > vol_mult)
        & (ind["recovery"] > recovery_frac)
    )
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    open_arr = open_.to_numpy()

    for i in entry_idx:
        target = min(i + hold_bars, n - 1)
        exit_pos = target
        for j in range(i + 1, target + 1):
            if close_arr[j] > open_arr[i]:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits