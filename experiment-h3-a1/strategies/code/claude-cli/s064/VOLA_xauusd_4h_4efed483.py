import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (5, 20, "int"),
    "vol_mult": (1.2, 3.0, "float"),
    "recovery_frac": (0.3, 0.7, "float"),
    "ma_n": (10, 35, "int"),
    "hold_max": (10, 40, "int"),
}


def indicators(df, vol_lookback, vol_mult, recovery_frac, ma_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    returns = close.pct_change()

    realized_vol = returns.rolling(vol_lookback).std()
    vol_median = realized_vol.rolling(100).median()

    cum_ret_3 = close.pct_change(3)

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    ma = close.rolling(ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["vol_ratio"] = realized_vol / vol_median
    out["cum_ret_3"] = cum_ret_3
    out["close_position"] = close_position
    out["ma"] = ma

    return out


def generate_signals(df, vol_lookback, vol_mult, recovery_frac, ma_n, hold_max):
    ind = indicators(df, vol_lookback, vol_mult, recovery_frac, ma_n, hold_max)
    close = df["close"]

    vol_expansion = ind["vol_ratio"] > vol_mult
    negative_drift = ind["cum_ret_3"] < 0
    recovered_close = ind["close_position"] > recovery_frac

    entries = (vol_expansion & negative_drift & recovered_close).fillna(False)

    above_ma = (close > ind["ma"]).fillna(False)

    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entry_positions = np.flatnonzero(entries.to_numpy())
    entry_set = set(entry_positions.tolist())
    above_ma_arr = above_ma.to_numpy()
    n = len(df)

    for i in range(n):
        if in_position:
            bars_held += 1
            if above_ma_arr[i] or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        if not in_position and i in entry_set:
            in_position = True
            bars_held = 0

    return entries, exits