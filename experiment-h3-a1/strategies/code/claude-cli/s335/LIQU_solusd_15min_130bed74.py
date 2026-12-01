import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_len": (10, 60, "int"),
    "k_sigma": (1.0, 4.0, "float"),
    "rev_frac": (0.4, 0.9, "float"),
    "range_mult": (1.0, 3.0, "float"),
    "hold_bars": (4, 40, "int"),
}


def indicators(df, ma_len, k_sigma, rev_frac, range_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(ma_len, min_periods=ma_len).mean()

    ret = close.pct_change()
    ret_std = ret.rolling(ma_len, min_periods=ma_len).std()

    lower_band = sma - k_sigma * ret_std * close.shift(1)

    bar_range = (high - low)
    avg_range20 = bar_range.rolling(20, min_periods=20).mean()

    close_pos = (close - low) / (high - low).replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["ret_std"] = ret_std
    out["lower_band"] = lower_band
    out["bar_range"] = bar_range
    out["avg_range20"] = avg_range20
    out["close_pos"] = close_pos
    return out


def generate_signals(df, ma_len, k_sigma, rev_frac, range_mult, hold_bars):
    ind = indicators(df, ma_len, k_sigma, rev_frac, range_mult, hold_bars)
    close = df["close"]

    extension = close < ind["lower_band"]
    reversal_pos = ind["close_pos"] > rev_frac
    range_expansion = ind["bar_range"] > (range_mult * ind["avg_range20"])

    valid = ind["sma"].notna() & ind["ret_std"].notna() & ind["avg_range20"].notna()

    entries = extension & reversal_pos & range_expansion & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    for i in range(n):
        if in_position:
            bars_held += 1
            back_to_mean = bool(close.iloc[i] >= ind["sma"].iloc[i]) if pd.notna(ind["sma"].iloc[i]) else False
            timed_out = bars_held >= hold_bars
            if back_to_mean or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        if entries.iloc[i] and not in_position:
            in_position = True
            bars_held = 0

    return entries, exits