import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (5, 20, "int"),
    "ma_slow": (20, 60, "int"),
    "vol_k": (0.8, 1.5, "float"),
    "stop_atr": (1.5, 5.0, "float"),
}


def indicators(df, ma_fast, ma_slow, vol_k, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    fast_ma = close.rolling(ma_fast).mean()
    slow_ma = close.rolling(ma_slow).mean()

    vol_fast = volume.rolling(10).mean()
    vol_slow = volume.rolling(50).mean()
    vol_ratio = vol_fast / vol_slow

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

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["ma_diff"] = fast_ma - slow_ma
    out["vol_fast"] = vol_fast
    out["vol_slow"] = vol_slow
    out["vol_ratio"] = vol_ratio
    out["atr"] = atr
    out["close_minus_slow"] = close - slow_ma
    return out


def generate_signals(df, ma_fast, ma_slow, vol_k, stop_atr):
    ind = indicators(df, ma_fast, ma_slow, vol_k, stop_atr)
    close = df["close"]

    fast_ma = ind["fast_ma"]
    slow_ma = ind["slow_ma"]
    vol_ratio = ind["vol_ratio"]
    atr = ind["atr"]

    fast_prev = fast_ma.shift(1)
    slow_prev = slow_ma.shift(1)

    cross_up = (fast_prev <= slow_prev) & (fast_ma > slow_ma)
    cross_down = (fast_prev >= slow_prev) & (fast_ma < slow_ma)

    vol_filter = vol_ratio > vol_k
    close_above_slow = close > slow_ma

    entry_signal = (cross_up & vol_filter & close_above_slow).fillna(False)
    cross_down = cross_down.fillna(False)

    valid = ~(fast_ma.isna() | slow_ma.isna() | atr.isna() | vol_ratio.isna())

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()
    entry_arr = entry_signal.to_numpy()
    cross_down_arr = cross_down.to_numpy()
    valid_arr = valid.to_numpy()

    in_position = False
    running_max = -np.inf

    for i in range(n):
        if not valid_arr[i]:
            continue

        if in_position:
            if close_arr[i] > running_max:
                running_max = close_arr[i]
            stop_hit = close_arr[i] < (running_max - stop_atr * atr_arr[i])
            if cross_down_arr[i] or stop_hit:
                exits[i] = True
                in_position = False
                running_max = -np.inf
            continue

        if entry_arr[i]:
            entries[i] = True
            in_position = True
            running_max = close_arr[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits