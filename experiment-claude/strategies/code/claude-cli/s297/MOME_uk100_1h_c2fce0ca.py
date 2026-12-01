import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_n": (5, 40, "int"),
    "exp_mult": (1.2, 2.5, "float"),
    "close_pos": (0.5, 0.95, "float"),
    "mom_n": (2, 20, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, range_n, exp_mult, close_pos, mom_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low
    avg_range_prev = bar_range.shift(1).rolling(range_n, min_periods=range_n).mean()
    range_ratio = bar_range / avg_range_prev

    close_position = (close - low) / (high - low).replace(0, np.nan)

    close_lag = close.shift(mom_n)
    momentum = close - close_lag

    signal_low = low.copy()

    out = pd.DataFrame({
        "bar_range": bar_range,
        "avg_range_prev": avg_range_prev,
        "range_ratio": range_ratio,
        "close_position": close_position,
        "momentum": momentum,
        "signal_low": signal_low,
    }, index=df.index)

    return out


def generate_signals(df, range_n, exp_mult, close_pos, mom_n, hold_bars):
    ind = indicators(df, range_n, exp_mult, close_pos, mom_n, hold_bars)

    range_ratio = ind["range_ratio"]
    close_position = ind["close_position"]
    momentum = ind["momentum"]

    entries = (
        (range_ratio > exp_mult)
        & (close_position > close_pos)
        & (momentum > 0)
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = df["close"]
    low = df["low"]

    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        signal_low_val = low.iloc[i]
        target_i = i + hold_bars
        stop_hit = False
        j = i + 1
        limit = min(target_i, n - 1)
        while j <= limit:
            if close.iloc[j] < signal_low_val:
                exits.iloc[j] = True
                stop_hit = True
                break
            j += 1
        if not stop_hit and target_i < n:
            exits.iloc[target_i] = True
        elif not stop_hit and target_i >= n and n - 1 >= i + 1:
            exits.iloc[n - 1] = True

    return entries, exits