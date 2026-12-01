import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (60, 250, "int"),
    "pullback_bars": (3, 20, "int"),
    "vol_ma": (10, 40, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_long, pullback_bars, vol_ma, hold_max):
    close = df["close"]
    volume = df["volume"]

    sma_long = close.rolling(ma_long, min_periods=ma_long).mean()
    close_ago = close.shift(pullback_bars)
    rolling_high_pullback = close.rolling(pullback_bars, min_periods=pullback_bars).max()
    vol_avg = volume.rolling(vol_ma, min_periods=vol_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma_long
    out["close_ago"] = close_ago
    out["pullback_ratio"] = close / close_ago
    out["rolling_high_pullback"] = rolling_high_pullback
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = volume / vol_avg
    out["above_regime"] = (close > sma_long).astype(float)
    return out


def generate_signals(df, ma_long, pullback_bars, vol_ma, hold_max):
    close = df["close"]
    volume = df["volume"]

    sma_long = close.rolling(ma_long, min_periods=ma_long).mean()
    close_ago = close.shift(pullback_bars)
    vol_avg = volume.rolling(vol_ma, min_periods=vol_ma).mean()
    rolling_high_pullback = close.rolling(pullback_bars, min_periods=pullback_bars).max()

    regime_up = close > sma_long
    shallow_pullback = close < close_ago
    no_capitulation = volume < vol_avg

    raw_entry = regime_up & shallow_pullback & no_capitulation
    raw_entry = raw_entry.fillna(False)

    pullback_resolved = close > rolling_high_pullback.shift(1)
    regime_broken = close < sma_long

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_vals = raw_entry.values
    pullback_resolved_vals = pullback_resolved.fillna(False).values
    regime_broken_vals = regime_broken.fillna(False).values

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            exit_now = (
                pullback_resolved_vals[i]
                or bars_in_position >= hold_max
                or regime_broken_vals[i]
            )
            if exit_now:
                exits[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_position = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits