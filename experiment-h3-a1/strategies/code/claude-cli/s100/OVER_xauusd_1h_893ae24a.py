import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_period": (100, 300, "int"),
    "hold_bars": (6, 48, "int"),
    "hora_cierre": (20, 23, "int"),
}


def indicators(df, sma_period, hold_bars, hora_cierre):
    sma = df["close"].rolling(window=sma_period, min_periods=sma_period).mean()
    sma_prev = sma.shift(1)
    close_prev = df["close"].shift(1)

    is_close_hour = (df.index.hour == hora_cierre)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["sma_prev"] = sma_prev
    out["close_prev"] = close_prev
    out["is_close_hour"] = is_close_hour.astype(float)
    out["trend_up_prev"] = (close_prev > sma_prev).astype(float)
    return out


def generate_signals(df, sma_period, hold_bars, hora_cierre):
    ind = indicators(df, sma_period, hold_bars, hora_cierre)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_close_hour = ind["is_close_hour"] == 1.0
    trend_up_prev = ind["trend_up_prev"] == 1.0
    sma_valid = ind["sma_prev"].notna()

    entry_condition = is_close_hour & trend_up_prev & sma_valid

    close = df["close"].values
    sma_arr = ind["sma"].values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    entry_idx = np.where(entry_condition.values)[0]

    in_position = False
    position_open_idx = -1

    for i in range(n):
        if in_position:
            bars_held = i - position_open_idx
            trend_broken = (not np.isnan(sma_arr[i])) and (close[i] < sma_arr[i])
            if bars_held >= hold_bars or trend_broken:
                exits_arr[i] = True
                in_position = False
                position_open_idx = -1

        if not in_position and entry_condition.values[i]:
            entries_arr[i] = True
            in_position = True
            position_open_idx = i

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits