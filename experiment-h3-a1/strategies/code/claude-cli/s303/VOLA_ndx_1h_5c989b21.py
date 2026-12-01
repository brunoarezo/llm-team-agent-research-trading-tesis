import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_exp": (1.2, 3.0, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, atr_n, k_exp, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_avg = true_range.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    vol_avg = volume.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    range_ratio = true_range / atr_avg
    bearish_expansion = (range_ratio > k_exp) & (close < open_)

    vol_ratio = volume / vol_avg

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr_avg"] = atr_avg
    out["range_ratio"] = range_ratio
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["bearish_expansion"] = bearish_expansion.astype(float)
    return out


def generate_signals(df, atr_n, k_exp, hold_max):
    ind = indicators(df, atr_n, k_exp, hold_max)
    high = df["high"]
    close = df["close"]

    bearish_expansion = ind["bearish_expansion"].astype(bool)
    vol_ratio = ind["vol_ratio"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    expansion_bar_idx = -1
    expansion_high = np.nan
    in_position = False
    bars_in_position = 0

    expansion_flag = bearish_expansion.values
    vol_ratio_values = vol_ratio.values
    high_values = high.values
    close_values = close.values

    pending_expansion_pos = -1

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if close_values[i] > expansion_high or bars_in_position >= hold_max:
                exits.iloc[i] = True
                in_position = False
                pending_expansion_pos = -1
            continue

        if pending_expansion_pos >= 0:
            vr = vol_ratio_values[i]
            if not np.isnan(vr) and vr < 1.0:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0
                expansion_high = high_values[pending_expansion_pos]
            pending_expansion_pos = -1

        if not np.isnan(expansion_flag[i]) and expansion_flag[i] == 1.0:
            pending_expansion_pos = i

    return entries, exits