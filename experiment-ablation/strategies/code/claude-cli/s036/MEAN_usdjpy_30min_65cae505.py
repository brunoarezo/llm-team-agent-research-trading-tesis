import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 40, "int"),
    "k": (1.2, 4.0, "float"),
    "close_frac": (0.1, 0.5, "float"),
    "h": (4, 48, "int"),
    "mid_frac": (0.3, 0.7, "float"),
}


def indicators(df, n, k, close_frac, h, mid_frac):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    bar_range = high - low
    median_range_prev = bar_range.rolling(window=n, min_periods=n).median().shift(1)
    min_low_prev = low.rolling(window=n, min_periods=n).min().shift(1)
    close_pos_frac = (close - low) / bar_range.replace(0, np.nan)

    bearish = close < open_
    range_extreme = bar_range > (k * median_range_prev)
    close_in_lower_zone = close_pos_frac < close_frac
    not_breakdown = close >= min_low_prev
    valid_range = bar_range > 0

    raw_entry = (bearish & range_extreme & close_in_lower_zone & not_breakdown & valid_range).fillna(False)
    target_price = low + mid_frac * bar_range

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["median_range_prev"] = median_range_prev
    out["min_low_prev"] = min_low_prev
    out["close_pos_frac"] = close_pos_frac
    out["raw_entry"] = raw_entry.astype(float)
    out["target_price"] = target_price
    return out


def generate_signals(df, n, k, close_frac, h, mid_frac):
    ind = indicators(df, n, k, close_frac, h, mid_frac)
    raw_entry = ind["raw_entry"] > 0.5
    target_price = ind["target_price"]
    high = df["high"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    current_target = np.nan
    bars_in_trade = 0

    for i in range(len(df)):
        if in_position:
            bars_in_trade += 1
            if high.iloc[i] >= current_target or bars_in_trade >= h:
                exits.iloc[i] = True
                in_position = False
                current_target = np.nan
                bars_in_trade = 0
            continue

        if raw_entry.iloc[i]:
            entries.iloc[i] = True
            in_position = True
            bars_in_trade = 0
            current_target = target_price.iloc[i]

    return entries, exits