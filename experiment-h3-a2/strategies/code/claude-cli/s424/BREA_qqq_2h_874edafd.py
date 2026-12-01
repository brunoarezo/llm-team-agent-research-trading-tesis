import pandas as pd
import numpy as np

PARAM_SPACE = {
    "channel_len": (15, 40, "int"),
    "atr_len": (14, 30, "int"),
    "thrust_mult": (0.0, 0.75, "float"),
    "exit_len": (7, 20, "int"),
    "hold_max": (30, 90, "int"),
}


def indicators(df, channel_len, atr_len, thrust_mult, exit_len, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()

    upper_channel = high.shift(1).rolling(window=channel_len, min_periods=channel_len).max()
    lower_channel = low.shift(1).rolling(window=exit_len, min_periods=exit_len).min()

    thrust_level = upper_channel + thrust_mult * atr
    thrust_distance = close - thrust_level

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["upper_channel"] = upper_channel
    out["lower_channel"] = lower_channel
    out["thrust_level"] = thrust_level
    out["thrust_distance"] = thrust_distance
    return out


def generate_signals(df, channel_len, atr_len, thrust_mult, exit_len, hold_max):
    ind = indicators(df, channel_len, atr_len, thrust_mult, exit_len, hold_max)

    close = df["close"]
    upper_channel = ind["upper_channel"]
    lower_channel = ind["lower_channel"]
    thrust_level = ind["thrust_level"]

    valid = upper_channel.notna() & lower_channel.notna() & ind["atr"].notna()

    entries = (close > thrust_level) & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    lower_vals = lower_channel.values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            channel_exit = (not np.isnan(lower_vals[i])) and (close_vals[i] < lower_vals[i])
            time_exit = bars_in_trade >= hold_max
            if channel_exit or time_exit:
                exits_vals[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entries_vals[i]:
                in_position = True
                bars_in_trade = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits