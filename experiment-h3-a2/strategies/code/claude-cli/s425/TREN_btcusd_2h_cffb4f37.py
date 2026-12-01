import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_n": (20, 100, "int"),
    "chandelier_mult": (1.5, 6.0, "float"),
    "atr_period": (10, 40, "int"),
}


def _atr(df, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_period, adjust=False, min_periods=atr_period).mean()
    return atr


def indicators(df, entry_n, chandelier_mult, atr_period):
    high = df["high"]
    close = df["close"]

    channel_high = high.rolling(window=entry_n, min_periods=entry_n).max().shift(1)
    atr = _atr(df, atr_period)

    entry_raw = close > channel_high

    n = len(df)
    running_max = np.full(n, np.nan)
    stop_level = np.full(n, np.nan)
    in_position = False
    cur_running_max = np.nan

    close_vals = close.to_numpy()
    high_vals = high.to_numpy()
    atr_vals = atr.to_numpy()
    entry_vals = entry_raw.to_numpy()

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                in_position = True
                cur_running_max = high_vals[i]
        else:
            if high_vals[i] > cur_running_max:
                cur_running_max = high_vals[i]

        if in_position:
            running_max[i] = cur_running_max
            stop = cur_running_max - chandelier_mult * atr_vals[i]
            stop_level[i] = stop
            if close_vals[i] < stop:
                in_position = False
                cur_running_max = np.nan

    out = pd.DataFrame(index=df.index)
    out["channel_high"] = channel_high
    out["atr"] = atr
    out["running_max"] = running_max
    out["stop_level"] = stop_level
    out["entry_raw"] = entry_raw
    return out


def generate_signals(df, entry_n, chandelier_mult, atr_period):
    high = df["high"]
    close = df["close"]

    channel_high = high.rolling(window=entry_n, min_periods=entry_n).max().shift(1)
    atr = _atr(df, atr_period)

    entry_raw = (close > channel_high).to_numpy()
    close_vals = close.to_numpy()
    high_vals = high.to_numpy()
    atr_vals = atr.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    cur_running_max = np.nan

    for i in range(n):
        if not in_position:
            if entry_raw[i] and not np.isnan(atr_vals[i]) and not np.isnan(channel_high.to_numpy()[i]):
                entries[i] = True
                in_position = True
                cur_running_max = high_vals[i]
            continue

        if high_vals[i] > cur_running_max:
            cur_running_max = high_vals[i]

        stop = cur_running_max - chandelier_mult * atr_vals[i]
        if close_vals[i] < stop:
            exits[i] = True
            in_position = False
            cur_running_max = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits