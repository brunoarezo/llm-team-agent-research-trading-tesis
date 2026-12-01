import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (80, 300, "int"),
    "ma_short": (10, 40, "int"),
    "k": (0.5, 3.0, "float"),
    "exp_max": (1.5, 5.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_long, ma_short, k, exp_max, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_long = close.rolling(ma_long).mean()
    sma_short = close.rolling(ma_short).mean()
    std_short = close.rolling(ma_short).std()
    lower_band = sma_short - k * std_short

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    bar_range = high - low
    range_ratio = bar_range / atr

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma_long
    out["sma_short"] = sma_short
    out["std_short"] = std_short
    out["lower_band"] = lower_band
    out["atr"] = atr
    out["range_ratio"] = range_ratio
    out["uptrend"] = (close > sma_long).astype(float)
    out["below_band"] = (close < lower_band).astype(float)
    out["not_extreme"] = (bar_range <= exp_max * atr).astype(float)
    return out


def generate_signals(df, ma_long, ma_short, k, exp_max, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_long = close.rolling(ma_long).mean()
    sma_short = close.rolling(ma_short).mean()
    std_short = close.rolling(ma_short).std()
    lower_band = sma_short - k * std_short

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()
    bar_range = high - low

    uptrend = close > sma_long
    below_band = close < lower_band
    not_extreme = bar_range <= exp_max * atr

    raw_entry = uptrend & below_band & not_extreme
    raw_entry = raw_entry.fillna(False)

    recover = close >= sma_short
    recover = recover.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    raw_entry_vals = raw_entry.to_numpy()
    recover_vals = recover.to_numpy()

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if recover_vals[i] or bars_in_trade >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits