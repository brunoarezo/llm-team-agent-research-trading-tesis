import pandas as pd
import numpy as np

PARAM_SPACE = {
    "breakout_len": (10, 60, "int"),
    "sma_len": (50, 250, "int"),
    "atr_mult": (1.0, 5.0, "float"),
    "max_bars": (15, 120, "int"),
}


def indicators(df, breakout_len, sma_len, atr_mult, max_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prior_high_max = high.shift(1).rolling(window=breakout_len, min_periods=breakout_len).max()
    sma = close.rolling(window=sma_len, min_periods=sma_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(window=20, min_periods=20).mean()

    out = pd.DataFrame(index=df.index)
    out["prior_high_max"] = prior_high_max
    out["sma"] = sma
    out["atr20"] = atr20
    out["atr_stop_dist"] = atr20 * atr_mult
    return out


def generate_signals(df, breakout_len, sma_len, atr_mult, max_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prior_high_max = high.shift(1).rolling(window=breakout_len, min_periods=breakout_len).max()
    sma = close.rolling(window=sma_len, min_periods=sma_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(window=20, min_periods=20).mean()

    raw_entry = (close > prior_high_max) & (close > sma)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    atr_vals = atr20.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    in_position = False
    bars_in_pos = 0
    max_close_since_entry = -np.inf

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_pos = 0
                max_close_since_entry = close_vals[i]
                continue
        else:
            bars_in_pos += 1
            if close_vals[i] > max_close_since_entry:
                max_close_since_entry = close_vals[i]

            atr_now = atr_vals[i]
            trailing_stop_hit = (
                not np.isnan(atr_now)
                and close_vals[i] <= max_close_since_entry - atr_mult * atr_now
            )
            time_stop_hit = bars_in_pos >= max_bars

            if trailing_stop_hit or time_stop_hit:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
                max_close_since_entry = -np.inf

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits