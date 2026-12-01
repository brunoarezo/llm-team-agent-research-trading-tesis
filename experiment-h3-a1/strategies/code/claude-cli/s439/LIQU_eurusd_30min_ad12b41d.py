import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "drop_bars": (3, 8, "int"),
    "atr_mult": (1.0, 3.5, "float"),
    "lookback": (30, 200, "int"),
    "vol_pct": (0.5, 0.95, "float"),
    "max_hold": (4, 16, "int"),
}


def indicators(df, drop_bars, atr_mult, lookback, vol_pct, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(lookback, min_periods=lookback).mean()

    cum_return = close - close.shift(drop_bars)
    drop_threshold = -atr_mult * atr

    vol_rank = volume.rolling(lookback, min_periods=lookback).rank(pct=True)

    sma_drop = close.rolling(drop_bars, min_periods=drop_bars).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["cum_return"] = cum_return
    out["drop_threshold"] = drop_threshold
    out["vol_rank"] = vol_rank
    out["sma_drop"] = sma_drop
    return out


def generate_signals(df, drop_bars, atr_mult, lookback, vol_pct, max_hold):
    ind = indicators(df, drop_bars, atr_mult, lookback, vol_pct, max_hold)
    close = df["close"]

    cascade = ind["cum_return"] < ind["drop_threshold"]
    high_activity = ind["vol_rank"] >= vol_pct

    entries = (cascade & high_activity).fillna(False)

    recovered = close > ind["sma_drop"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    recovered_arr = recovered.fillna(False).to_numpy()

    for i in entry_idx:
        limit = min(i + max_hold, n - 1)
        exit_pos = None
        for j in range(i + 1, limit + 1):
            if recovered_arr[j]:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit
        exits.iloc[exit_pos] = True

    return entries, exits