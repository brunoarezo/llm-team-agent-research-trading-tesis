import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 80, "int"),
    "band_mult": (1.0, 3.0, "float"),
    "down_bars": (2, 6, "int"),
    "exit_ma": (5, 40, "int"),
    "hold_max": (4, 24, "int"),
}


def indicators(df, lookback, band_mult, down_bars, exit_ma, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(lookback, min_periods=lookback).mean()
    sd = close.rolling(lookback, min_periods=lookback).std()
    lower_band = ma - band_mult * sd

    roll_high = high.rolling(lookback, min_periods=lookback).max()
    roll_low = low.rolling(lookback, min_periods=lookback).min()
    range_pos = (close - roll_low) / (roll_high - roll_low)

    down_bar = (close < df["open"]).astype(int)
    down_count = down_bar.rolling(down_bars + 1, min_periods=down_bars + 1).sum()

    cum_ret_window = close.pct_change(down_bars)
    is_most_negative = cum_ret_window <= cum_ret_window.rolling(
        lookback, min_periods=lookback
    ).min()

    exit_ma_series = close.rolling(exit_ma, min_periods=exit_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["range_pos"] = range_pos
    out["down_count"] = down_count
    out["cum_ret_window"] = cum_ret_window
    out["is_most_negative"] = is_most_negative.astype(float)
    out["exit_ma"] = exit_ma_series
    return out


def generate_signals(df, lookback, band_mult, down_bars, exit_ma, hold_max):
    close = df["close"]
    ind = indicators(df, lookback, band_mult, down_bars, exit_ma, hold_max)

    below_band = close < ind["lower_band"]
    low_range = ind["range_pos"] < 0.2
    panic_drop = (ind["down_count"] >= down_bars) | ind["is_most_negative"].astype(bool)

    raw_entry = below_band & low_range & panic_drop
    raw_entry = raw_entry.fillna(False)

    valid = ind["lower_band"].notna() & ind["range_pos"].notna() & ind["down_count"].notna()
    raw_entry = raw_entry & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    pending_entry = False

    exit_ma_vals = ind["exit_ma"]
    close_vals = close

    for i in range(n):
        if pending_entry and not in_position:
            entries.iloc[i] = True
            in_position = True
            bars_held = 0
            pending_entry = False
            continue

        if in_position:
            bars_held += 1
            reached_ma = pd.notna(exit_ma_vals.iloc[i]) and close_vals.iloc[i] >= exit_ma_vals.iloc[i]
            time_stop = bars_held >= hold_max
            if reached_ma or time_stop:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                continue

        if not in_position and not pending_entry:
            if raw_entry.iloc[i]:
                pending_entry = True

    return entries, exits