import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 2, "int"),
    "sma_len": (10, 60, "int"),
    "hold_bars": (2, 4, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, dia_entrada, sma_len, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(sma_len).mean()

    prev_close = close.shift(1)
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    dow = df.index.dayofweek
    dow_series = pd.Series(dow, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["dow"] = dow_series
    return out


def generate_signals(df, dia_entrada, sma_len, hold_bars, stop_atr):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, dia_entrada, sma_len, hold_bars, stop_atr)
    sma_prev = ind["sma"].shift(1)
    atr = ind["atr"]
    dow = ind["dow"]

    close_prev = close.shift(1)

    trend_ok = close_prev > sma_prev
    is_entry_day = dow == dia_entrada

    entries = (is_entry_day & trend_ok).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_low = low_arr[i]
            entry_atr = atr_arr[i] if not np.isnan(atr_arr[i]) else 0.0
            continue

        if in_position:
            bars_held = i - entry_idx
            stop_level = entry_low - stop_atr * entry_atr
            stop_hit = (not np.isnan(entry_atr)) and (close_arr[i] < stop_level)
            time_exit = bars_held >= hold_bars

            if stop_hit or time_exit:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
                entry_atr = np.nan

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits