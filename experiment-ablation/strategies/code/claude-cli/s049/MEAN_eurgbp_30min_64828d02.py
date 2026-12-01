import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (10, 60, "int"),
    "z_entry": (1.5, 3.5, "float"),
    "atr_mult": (1.2, 2.6, "float"),
    "m_bars": (10, 80, "int"),
    "z_stop": (3.0, 5.5, "float"),
}


def indicators(df, n, z_entry, atr_mult, m_bars, z_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    mean = close.rolling(n).mean()
    std = close.rolling(n).std()
    zscore = (close - mean) / std.replace(0, np.nan)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / 14, adjust=False, min_periods=14).mean()
    atr_median = atr.rolling(n).median()
    atr_ratio = atr / atr_median.replace(0, np.nan)

    bullish_bar = close > df["open"]

    out = pd.DataFrame(index=df.index)
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["atr_ratio"] = atr_ratio
    out["bullish_bar"] = bullish_bar
    return out


def generate_signals(df, n, z_entry, atr_mult, m_bars, z_stop):
    ind = indicators(df, n, z_entry, atr_mult, m_bars, z_stop)
    zscore = ind["zscore"]
    atr_ratio = ind["atr_ratio"]
    bullish_bar = ind["bullish_bar"]

    valid = zscore.notna() & atr_ratio.notna()

    entry_condition = (
        (zscore < -z_entry)
        & (atr_ratio <= atr_mult)
        & bullish_bar
        & valid
    )

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    z_vals = zscore.values
    entry_vals = entry_condition.values
    valid_vals = valid.values

    entries_arr = np.zeros(n_bars, dtype=bool)
    exits_arr = np.zeros(n_bars, dtype=bool)

    for i in range(n_bars):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            z_i = z_vals[i]
            is_valid = valid_vals[i]

            hit_mean = is_valid and z_i >= 0
            hit_stop = is_valid and z_i <= -z_stop
            hit_timeout = bars_in_pos >= m_bars

            if hit_mean or hit_stop or hit_timeout:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits