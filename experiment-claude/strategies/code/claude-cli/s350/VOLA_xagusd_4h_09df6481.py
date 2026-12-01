import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_win": (10, 60, "int"),
    "range_mult": (1.2, 3.0, "float"),
    "close_pos": (0.5, 0.9, "float"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, range_win, range_mult, close_pos, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low
    rolling_mean_range = bar_range.rolling(range_win).mean()
    range_ratio = bar_range / rolling_mean_range

    denom = (high - low).replace(0, np.nan)
    close_position = (close - low) / denom

    down_bar = (close < close.shift(1)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["rolling_mean_range"] = rolling_mean_range
    out["range_ratio"] = range_ratio
    out["close_position"] = close_position
    out["down_bar"] = down_bar
    return out


def generate_signals(df, range_win, range_mult, close_pos, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, range_win, range_mult, close_pos, hold_bars)
    range_ratio = ind["range_ratio"]
    close_position = ind["close_position"]
    down_bar = ind["down_bar"]

    signal_bar = (
        (range_ratio > range_mult)
        & (close_position > close_pos)
        & (down_bar == 1.0)
    )
    signal_bar = signal_bar.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0
    signal_high = np.nan
    signal_low = np.nan

    sig_arr = signal_bar.values
    high_arr = high.values
    low_arr = low.values
    close_arr = close.values
    n = len(df)

    for i in range(n):
        if in_position:
            bars_in_position += 1
            exit_now = False
            if close_arr[i] > signal_high:
                exit_now = True
            elif close_arr[i] < signal_low:
                exit_now = True
            elif bars_in_position >= hold_bars:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0
                signal_high = np.nan
                signal_low = np.nan
                continue

        if not in_position and sig_arr[i]:
            entries.iloc[i] = True
            in_position = True
            bars_in_position = 0
            signal_high = high_arr[i]
            signal_low = low_arr[i]

    return entries, exits