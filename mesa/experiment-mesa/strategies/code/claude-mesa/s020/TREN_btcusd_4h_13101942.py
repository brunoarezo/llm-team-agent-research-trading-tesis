import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_trend": (5, 40, "int"),
    "vr_max": (0.5, 1.2, "float"),
    "hold_max": (6, 60, "int"),
}

N_SHORT = 10
N_LONG = 90


def indicators(df, n_trend, vr_max, hold_max):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    vol_short = log_ret.rolling(N_SHORT).std()
    vol_long = log_ret.rolling(N_LONG).std()
    vol_ratio = vol_short / vol_long

    close_shift_n = close.shift(n_trend)
    trend_up = close > close_shift_n
    trend_down = close < close_shift_n

    broker_hour = df.index.hour
    hour_ok = pd.Series(broker_hour != 0, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["vol_short"] = vol_short
    out["vol_long"] = vol_long
    out["vol_ratio"] = vol_ratio
    out["close_shift_n"] = close_shift_n
    out["trend_up"] = trend_up
    out["trend_down"] = trend_down
    out["hour_ok"] = hour_ok
    return out


def generate_signals(df, n_trend, vr_max, hold_max):
    ind = indicators(df, n_trend, vr_max, hold_max)

    entries_raw = ind["trend_up"] & (ind["vol_ratio"] <= vr_max) & ind["hour_ok"]
    entries_raw = entries_raw.fillna(False)

    exit_trend = ind["trend_down"] & ind["hour_ok"]
    exit_trend = exit_trend.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entries_arr = entries_raw.to_numpy()
    exit_trend_arr = exit_trend.to_numpy()

    in_position = False
    bars_in_position = 0

    for t in range(n):
        if not in_position:
            if entries_arr[t]:
                entries[t] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exit_trend_arr[t] or bars_in_position >= hold_max:
                exits[t] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits