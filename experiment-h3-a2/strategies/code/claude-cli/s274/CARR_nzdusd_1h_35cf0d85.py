import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_larga": (100, 300, "int"),
    "hora_ini": (0, 5, "int"),
    "hora_fin": (3, 10, "int"),
    "hold_bars": (4, 16, "int"),
}


def indicators(df, ma_larga, hora_ini, hora_fin, hold_bars):
    close = df["close"]

    ma = close.rolling(window=ma_larga, min_periods=ma_larga).mean()
    above_ma = (close > ma).astype(float)
    weak_close = (close < close.shift(1)).astype(float)

    hour = pd.Series(df.index.hour, index=df.index)
    if hora_ini <= hora_fin:
        in_session = ((hour >= hora_ini) & (hour <= hora_fin)).astype(float)
    else:
        in_session = ((hour >= hora_ini) | (hour <= hora_fin)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["ma_larga"] = ma
    out["above_ma"] = above_ma
    out["weak_close"] = weak_close
    out["in_session"] = in_session
    return out


def generate_signals(df, ma_larga, hora_ini, hora_fin, hold_bars):
    close = df["close"]
    n = len(df)

    ind = indicators(df, ma_larga, hora_ini, hora_fin, hold_bars)
    ma = ind["ma_larga"]
    above_ma = ind["above_ma"] > 0.5
    weak_close = ind["weak_close"] > 0.5
    in_session = ind["in_session"] > 0.5

    valid = ma.notna()

    entry_cond = valid & in_session & above_ma & weak_close

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    ma_vals = ma.to_numpy()
    entry_cond_vals = entry_cond.to_numpy()
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            below_ma_now = not np.isnan(ma_vals[i]) and close_vals[i] < ma_vals[i]
            time_exit = bars_in_trade >= hold_bars
            if below_ma_now or time_exit:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
            continue

        if entry_cond_vals[i]:
            entries_arr[i] = True
            in_position = True
            bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits