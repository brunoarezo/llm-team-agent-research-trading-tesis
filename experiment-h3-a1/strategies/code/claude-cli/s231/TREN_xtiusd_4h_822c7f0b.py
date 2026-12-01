import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "ma_n": (10, 100, "int"),
    "exit_n": (5, 40, "int"),
    "atr_n": (7, 30, "int"),
    "atr_mult": (1.5, 5.0, "float"),
}


def indicators(df, donchian_n, ma_n, exit_n, atr_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high = high.rolling(donchian_n).max().shift(1)
    donchian_low_exit = low.rolling(exit_n).min().shift(1)
    ma = close.rolling(ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["ma"] = ma
    out["atr"] = atr
    return out


def generate_signals(df, donchian_n, ma_n, exit_n, atr_n, atr_mult):
    close = df["close"]
    high = df["high"]

    ind = indicators(df, donchian_n, ma_n, exit_n, atr_n, atr_mult)
    donchian_high = ind["donchian_high"]
    donchian_low_exit = ind["donchian_low_exit"]
    ma = ind["ma"]
    atr = ind["atr"]

    breakout = close > donchian_high
    above_ma = close > ma
    entries = (breakout & above_ma).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    running_max = -np.inf

    close_vals = close.values
    high_vals = high.values
    entries_vals = entries.values
    exit_low_vals = donchian_low_exit.values
    atr_vals = atr.values

    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            if high_vals[i] > running_max:
                running_max = high_vals[i]

            trailing_stop = running_max - atr_mult * atr_vals[i] if not np.isnan(atr_vals[i]) else -np.inf
            channel_stop = exit_low_vals[i] if not np.isnan(exit_low_vals[i]) else -np.inf

            stop_level = max(trailing_stop, channel_stop)

            if close_vals[i] < stop_level:
                exits_vals[i] = True
                in_position = False
                running_max = -np.inf
        else:
            if entries_vals[i]:
                in_position = True
                running_max = high_vals[i]

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits