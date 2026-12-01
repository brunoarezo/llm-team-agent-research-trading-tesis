import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 80, "int"),
    "slope_n": (10, 60, "int"),
    "exit_n": (10, 50, "int"),
    "atr_mult": (1.5, 5.0, "float"),
}


def indicators(df, donchian_n, slope_n, exit_n, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_upper = high.rolling(donchian_n).max().shift(1)
    donchian_lower_exit = low.rolling(exit_n).min().shift(1)

    slope_ref = close.shift(slope_n)
    slope = close - slope_ref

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

    running_max_since_entry = close.cummax()
    trailing_stop_level = running_max_since_entry - atr_mult * atr

    out = pd.DataFrame(index=df.index)
    out["donchian_upper"] = donchian_upper
    out["donchian_lower_exit"] = donchian_lower_exit
    out["slope"] = slope
    out["atr"] = atr
    out["trailing_stop_level"] = trailing_stop_level
    out["close"] = close
    return out


def generate_signals(df, donchian_n, slope_n, exit_n, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_upper = high.rolling(donchian_n).max().shift(1)
    donchian_lower_exit = low.rolling(exit_n).min().shift(1)

    slope_ref = close.shift(slope_n)
    slope_positive = close > slope_ref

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

    breakout = close > donchian_upper
    entries = (breakout & slope_positive).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    peak_since_entry = -np.inf

    close_vals = close.values
    donchian_lower_vals = donchian_lower_exit.values
    atr_vals = atr.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            if close_vals[i] > peak_since_entry:
                peak_since_entry = close_vals[i]

            channel_exit = (
                not np.isnan(donchian_lower_vals[i])
                and close_vals[i] < donchian_lower_vals[i]
            )
            stop_level = (
                peak_since_entry - atr_mult * atr_vals[i]
                if not np.isnan(atr_vals[i])
                else -np.inf
            )
            stop_exit = close_vals[i] < stop_level

            if channel_exit or stop_exit:
                exits.iloc[i] = True
                in_position = False
                peak_since_entry = -np.inf
        else:
            if entries_vals[i]:
                in_position = True
                peak_since_entry = close_vals[i]

    return entries, exits