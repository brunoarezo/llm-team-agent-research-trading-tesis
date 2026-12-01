import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_pos": (0.1, 0.4, "float"),
    "vol_mult": (1.2, 3.0, "float"),
    "last_n": (5, 30, "int"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, close_pos, vol_mult, last_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    rng = (high - low).replace(0, np.nan)
    close_position = (close - low) / rng

    avg_vol_last_n = volume.rolling(window=last_n, min_periods=last_n).mean()
    vol_ratio = volume / avg_vol_last_n

    bar_return = close - open_

    threshold_price = low + close_pos * (high - low)

    out = pd.DataFrame(index=df.index)
    out["close_position"] = close_position
    out["avg_vol_last_n"] = avg_vol_last_n
    out["vol_ratio"] = vol_ratio
    out["bar_return"] = bar_return
    out["threshold_price"] = threshold_price
    return out


def generate_signals(df, close_pos, vol_mult, last_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, close_pos, vol_mult, last_n, hold_bars)

    weak_close = close < ind["threshold_price"]
    expanded_volume = ind["vol_ratio"] > vol_mult
    negative_bar = close < open_

    entries = (weak_close & expanded_volume & negative_bar).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.where(entries.values)[0]
    close_vals = close.values
    high_vals = high.values

    for i in entry_idx:
        entry_high = high_vals[i]
        exit_i = min(i + hold_bars, n - 1)
        reached = False
        for j in range(i + 1, min(i + hold_bars, n - 1) + 1):
            if close_vals[j] > entry_high:
                exit_i = j
                reached = True
                break
        exits.iloc[exit_i] = True
        if not reached:
            exits.iloc[min(i + hold_bars, n - 1)] = True

    return entries, exits