import pandas as pd
import numpy as np

PARAM_SPACE = {
    "channel_len": (10, 70, "int"),
    "hold_bars": (3, 30, "int"),
    "stop_len": (3, 20, "int"),
}


def indicators(df, channel_len, hold_bars, stop_len):
    close = df["close"]

    prior_close = close.shift(1)
    channel_high = prior_close.rolling(window=channel_len, min_periods=channel_len).max()
    stop_low = prior_close.rolling(window=stop_len, min_periods=stop_len).min()

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["channel_high"] = channel_high
    out["stop_low"] = stop_low
    out["breakout"] = (close > channel_high).astype(float)
    out["stop_trigger"] = (close < stop_low).astype(float)

    return out


def generate_signals(df, channel_len, hold_bars, stop_len):
    close = df["close"]
    n = len(df)

    prior_close = close.shift(1)
    channel_high = prior_close.rolling(window=channel_len, min_periods=channel_len).max()
    stop_low = prior_close.rolling(window=stop_len, min_periods=stop_len).min()

    breakout = (close > channel_high).fillna(False).to_numpy()
    stop_hit = (close < stop_low).fillna(False).to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if stop_hit[i] or bars_in_trade >= hold_bars:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
            continue

        if breakout[i]:
            entries[i] = True
            in_position = True
            bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits