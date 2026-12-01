import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),
    "pct_vol": (0.2, 0.8, "float"),
    "lookback": (60, 500, "int"),
    "hold_bars": (4, 24, "int"),
    "hora_cierre": (18, 22, "int"),
}


def indicators(df, vol_n, pct_vol, lookback, hold_bars, hora_cierre):
    log_ret = np.log(df["close"] / df["close"].shift(1))
    realized_vol = log_ret.rolling(vol_n).std()

    vol_rank = realized_vol.rolling(lookback).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )

    hour = df.index.hour
    is_close_bar = pd.Series(hour == hora_cierre, index=df.index)
    is_open_bar = pd.Series(hour >= 13, index=df.index) & pd.Series(
        (hour == 13) | ((hour.to_series(index=df.index).shift(1).fillna(0) < 13)), index=df.index
    )

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = realized_vol
    out["vol_rank"] = vol_rank
    out["is_close_bar"] = is_close_bar.astype(float)
    return out


def generate_signals(df, vol_n, pct_vol, lookback, hold_bars, hora_cierre):
    log_ret = np.log(df["close"] / df["close"].shift(1))
    realized_vol = log_ret.rolling(vol_n).std()
    vol_rank = realized_vol.rolling(lookback).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )

    hour = pd.Series(df.index.hour, index=df.index)
    is_close_bar = hour == hora_cierre

    prev_hour = hour.shift(1)
    is_reopen_bar = (hour >= 13) & (prev_hour < 13)
    is_reopen_bar = is_reopen_bar.fillna(False)

    entries = is_close_bar & (vol_rank < pct_vol)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entry_idx = -1

    entries_arr = entries.to_numpy()
    reopen_arr = is_reopen_bar.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            forced_exit = bars_held >= hold_bars
            natural_exit = reopen_arr[i] and i > entry_idx
            if forced_exit or natural_exit:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                entry_idx = -1
                continue

        if entries_arr[i]:
            in_position = True
            bars_held = 0
            entry_idx = i

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits