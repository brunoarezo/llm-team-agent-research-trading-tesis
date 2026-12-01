import pandas as pd
import numpy as np

PARAM_SPACE = {
    "chan_in": (40, 160, "int"),
    "chan_out": (10, 80, "int"),
    "atr_n": (7, 30, "int"),
    "stop_atr": (1.5, 5.0, "float"),
}


def indicators(df, chan_in, chan_out, atr_n, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    upper_channel = high.shift(1).rolling(window=chan_in, min_periods=chan_in).max()
    lower_channel = low.shift(1).rolling(window=chan_out, min_periods=chan_out).min()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["upper_channel"] = upper_channel
    out["lower_channel"] = lower_channel
    out["atr"] = atr
    out["true_range"] = tr
    return out


def generate_signals(df, chan_in, chan_out, atr_n, stop_atr):
    ind = indicators(df, chan_in, chan_out, atr_n, stop_atr)
    close = df["close"]
    upper_channel = ind["upper_channel"]
    lower_channel = ind["lower_channel"]
    atr = ind["atr"]

    entry_trigger = close > upper_channel
    exit_channel_trigger = close < lower_channel

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    highest_close = -np.inf

    close_vals = close.values
    atr_vals = atr.values
    entry_vals = entry_trigger.values
    exit_ch_vals = exit_channel_trigger.values

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries[i] = True
                in_position = True
                highest_close = close_vals[i]
        else:
            if close_vals[i] > highest_close:
                highest_close = close_vals[i]

            stop_hit = False
            if not np.isnan(atr_vals[i]):
                stop_price = highest_close - stop_atr * atr_vals[i]
                if close_vals[i] < stop_price:
                    stop_hit = True

            if exit_ch_vals[i] or stop_hit:
                exits[i] = True
                in_position = False
                highest_close = -np.inf

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits