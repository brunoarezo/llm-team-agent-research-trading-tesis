import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_rollover": (18, 23, "int"),
    "ma_n": (20, 200, "int"),
    "hold_bars": (1, 12, "int"),
    "stop_pct": (0.002, 0.02, "float"),
}


def indicators(df, hora_rollover, ma_n, hold_bars, stop_pct):
    close = df["close"]
    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    is_rollover_hour = pd.Series(df.index.hour == hora_rollover, index=df.index)
    regime_ok = close.shift(1) > ma

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["close_prev"] = close.shift(1)
    out["is_rollover_hour"] = is_rollover_hour.astype(float)
    out["regime_ok"] = regime_ok.astype(float)
    return out


def generate_signals(df, hora_rollover, ma_n, hold_bars, stop_pct):
    close = df["close"]
    n = len(df)

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    regime_ok = close.shift(1) > ma
    is_rollover_hour = pd.Series(df.index.hour == hora_rollover, index=df.index)

    entries = (is_rollover_hour & regime_ok).fillna(False)

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            ret = (close_arr[i] / entry_price) - 1.0
            hit_stop = ret < -stop_pct
            hit_time = bars_held >= hold_bars
            if hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_price = close_arr[i]

    exits = pd.Series(exits_arr, index=df.index)
    entries = pd.Series(entries_arr, index=df.index)

    return entries, exits