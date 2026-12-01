import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ema_len": (20, 260, "int"),
    "vol_len": (40, 420, "int"),
    "vol_q": (0.40, 0.80, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df, ema_len, vol_len, vol_q, hold_max):
    close = df["close"]
    volume = df["volume"]

    ema = close.ewm(span=ema_len, adjust=False).mean()
    vol_threshold = volume.rolling(vol_len).quantile(vol_q)
    vol_median = volume.rolling(vol_len).median()
    below_median = (volume < vol_median).astype(int)
    low_vol_streak = below_median.groupby(
        (below_median == 0).cumsum()
    ).cumsum()

    out = pd.DataFrame(index=df.index)
    out["ema"] = ema
    out["vol_threshold"] = vol_threshold
    out["vol_median"] = vol_median
    out["low_vol_streak"] = low_vol_streak
    out["dist_to_ema"] = close - ema
    return out


def generate_signals(df, ema_len, vol_len, vol_q, hold_max):
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, ema_len, vol_len, vol_q, hold_max)
    ema = ind["ema"]
    vol_threshold = ind["vol_threshold"]
    low_vol_streak = ind["low_vol_streak"]

    prev_close = close.shift(1)

    raw_entry = (
        (close > ema)
        & (volume > vol_threshold)
        & (close > prev_close)
    ).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_arr = close.to_numpy()
    ema_arr = ema.to_numpy()
    streak_arr = low_vol_streak.to_numpy()
    raw_entry_arr = raw_entry.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_trend = close_arr[i] < ema_arr[i]
            exit_stale = streak_arr[i] >= 3
            exit_hold = bars_held >= hold_max
            if exit_trend or exit_stale or exit_hold:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry_arr[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits