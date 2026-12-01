import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 40, "int"),
    "k_band": (1.0, 3.5, "float"),
    "range_mult": (0.7, 2.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, ma_n, k_band, range_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma = close.rolling(ma_n, min_periods=ma_n).mean()
    std = close.rolling(ma_n, min_periods=ma_n).std()
    lower_band = sma - k_band * std

    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = true_range.rolling(ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["lower_band"] = lower_band
    out["true_range"] = true_range
    out["atr"] = atr
    out["range_ratio"] = true_range / atr
    return out


def generate_signals(df, ma_n, k_band, range_mult, hold_max):
    ind = indicators(df, ma_n, k_band, range_mult, hold_max)
    close = df["close"]

    below_band = close < ind["lower_band"]
    non_expansive = ind["true_range"] <= range_mult * ind["atr"]

    valid = ind["sma"].notna() & ind["std"].notna() & ind["atr"].notna()

    raw_entry = below_band & non_expansive & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    sma_vals = ind["sma"].values
    raw_entry_vals = raw_entry.values

    for i in range(len(df)):
        if in_position:
            bars_in_trade += 1
            exit_by_ma = (not np.isnan(sma_vals[i])) and close_vals[i] > sma_vals[i]
            exit_by_time = bars_in_trade >= hold_max
            if exit_by_ma or exit_by_time:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
            continue

        if raw_entry_vals[i]:
            entries.iloc[i] = True
            in_position = True
            bars_in_trade = 0

    return entries, exits