import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_pos": (0.1, 0.4, "float"),
    "vol_mult": (1.2, 2.5, "float"),
    "last_n": (10, 40, "int"),
    "slow_ma": (30, 150, "int"),
    "hold_bars": (2, 10, "int"),
}


def indicators(df, close_pos, vol_mult, last_n, slow_ma, hold_bars):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    rng = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / rng

    vol_avg_recent = volume.rolling(window=last_n, min_periods=last_n).mean()
    sma_slow = close.rolling(window=slow_ma, min_periods=slow_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["close_pos_in_range"] = close_pos_in_range
    out["vol_avg_recent"] = vol_avg_recent
    out["sma_slow"] = sma_slow
    out["bearish_close"] = (close < open_).astype(float)
    out["vol_ratio"] = volume / vol_avg_recent
    return out


def generate_signals(df, close_pos, vol_mult, last_n, slow_ma, hold_bars):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ind = indicators(df, close_pos, vol_mult, last_n, slow_ma, hold_bars)

    rng = (high - low)
    cond_close_low = close < (low + close_pos * rng)
    cond_bearish = close < open_
    cond_vol = volume > vol_mult * ind["vol_avg_recent"]
    cond_structure = close > ind["sma_slow"]

    entries = cond_close_low & cond_bearish & cond_vol & cond_structure
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    high_vals = high.to_numpy()
    close_vals = close.to_numpy()

    for i in entry_idx:
        entry_high = high_vals[i]
        target_exit = min(i + hold_bars, n - 1)
        exit_pos = target_exit
        for j in range(i + 1, min(i + hold_bars + 1, n)):
            if close_vals[j] > entry_high:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits