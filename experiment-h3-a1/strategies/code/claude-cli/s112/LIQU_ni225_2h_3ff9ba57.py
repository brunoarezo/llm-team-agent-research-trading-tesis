import pandas as pd
import numpy as np

PARAM_SPACE = {
    "act_n": (3, 15, "int"),
    "act_long": (10, 50, "int"),
    "act_ratio": (0.3, 0.9, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, act_n, act_long, act_ratio, hold_max):
    volume = df["volume"]
    close = df["close"]

    act_short_ma = volume.rolling(window=act_n, min_periods=act_n).mean()
    act_long_ma = volume.rolling(window=act_long, min_periods=act_long).mean()
    close_long_ma = close.rolling(window=act_long, min_periods=act_long).mean()
    activity_ratio = act_short_ma / act_long_ma

    out = pd.DataFrame(
        {
            "act_short_ma": act_short_ma,
            "act_long_ma": act_long_ma,
            "close_long_ma": close_long_ma,
            "activity_ratio": activity_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, act_n, act_long, act_ratio, hold_max):
    ind = indicators(df, act_n, act_long, act_ratio, hold_max)

    low_activity = (ind["act_short_ma"] < act_ratio * ind["act_long_ma"]).fillna(False)
    trend_up = (df["close"] > ind["close_long_ma"]).fillna(False)
    raw_entry = (low_activity & trend_up).to_numpy(dtype=bool, copy=True)

    activity_recovered = (ind["act_short_ma"] > ind["act_long_ma"]).fillna(False)
    raw_exit_signal = activity_recovered.to_numpy(dtype=bool, copy=True)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if raw_exit_signal[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s