import pandas as pd
import numpy as np

PARAM_SPACE = {
    "act_n": (10, 60, "int"),
    "act_pct": (90.0, 99.0, "float"),
    "ret_k": (0.3, 2.0, "float"),
    "atr_n": (7, 30, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, act_n, act_pct, ret_k, atr_n, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    vol_ma = volume.rolling(act_n, min_periods=act_n).mean()
    act = volume / vol_ma

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_ret = close / open_ - 1.0
    thresh = -ret_k * (atr / close)

    act_percentile = act.rolling(500, min_periods=act_n).apply(
        lambda x: (x < x[-1]).mean() * 100.0, raw=True
    )

    mid_point = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["act"] = act
    out["atr"] = atr
    out["bar_ret"] = bar_ret
    out["thresh"] = thresh
    out["act_percentile"] = act_percentile
    out["mid_point"] = mid_point
    return out


def generate_signals(df, act_n, act_pct, ret_k, atr_n, hold_max):
    ind = indicators(df, act_n, act_pct, ret_k, atr_n, hold_max)
    close = df["close"]
    open_ = df["open"]

    is_bearish = close < open_
    activity_spike = ind["act_percentile"] >= act_pct
    strong_drop = ind["bar_ret"] < ind["thresh"]

    valid = ind["act"].notna() & ind["atr"].notna() & ind["act_percentile"].notna()

    entry_signal = valid & activity_spike & is_bearish & strong_drop

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_mid = np.nan

    entry_arr = entry_signal.to_numpy()
    close_arr = close.to_numpy()
    mid_arr = ind["mid_point"].to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if close_arr[i] > entry_mid or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_mid = np.nan
            continue

        if entry_arr[i]:
            entries_arr[i] = True
            in_position = True
            entry_idx = i
            entry_mid = mid_arr[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits