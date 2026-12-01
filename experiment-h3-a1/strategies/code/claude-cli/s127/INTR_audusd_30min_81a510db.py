import pandas as pd
import numpy as np

PARAM_SPACE = {
    "h_in": (0, 10, "int"),
    "h_out": (6, 16, "int"),
    "ma_n": (10, 100, "int"),
    "atr_n": (5, 30, "int"),
    "stop_mult": (0.5, 4.0, "float"),
}


def indicators(df, h_in, h_out, ma_n, atr_n, stop_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    dates = df.index.normalize()
    daily_close = close.groupby(dates).last()
    daily_close_prev1 = daily_close.shift(1)
    daily_close_prev2 = daily_close.shift(2)

    prev_close_1 = pd.Series(dates.map(daily_close_prev1).values, index=df.index)
    prev_close_2 = pd.Series(dates.map(daily_close_prev2).values, index=df.index)
    session_diff = prev_close_1 - prev_close_2

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["prev_close_1"] = prev_close_1
    out["prev_close_2"] = prev_close_2
    out["session_diff"] = session_diff
    out["hour"] = hour
    return out


def generate_signals(df, h_in, h_out, ma_n, atr_n, stop_mult):
    ind = indicators(df, h_in, h_out, ma_n, atr_n, stop_mult)

    close_vals = df["close"].values
    ma_vals = ind["ma"].values
    atr_vals = ind["atr"].values
    session_diff_vals = ind["session_diff"].values
    hour_vals = ind["hour"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    stop_level = -np.inf

    for i in range(n):
        if in_position:
            if hour_vals[i] >= h_out or close_vals[i] <= stop_level:
                exits[i] = True
                in_position = False
                stop_level = -np.inf
            continue

        in_window = (hour_vals[i] >= h_in) and (hour_vals[i] < h_out)
        if not in_window:
            continue
        if np.isnan(session_diff_vals[i]) or session_diff_vals[i] <= 0:
            continue
        if np.isnan(ma_vals[i]) or close_vals[i] <= ma_vals[i]:
            continue
        if np.isnan(atr_vals[i]):
            continue

        entries[i] = True
        in_position = True
        stop_level = close_vals[i] - stop_mult * atr_vals[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s