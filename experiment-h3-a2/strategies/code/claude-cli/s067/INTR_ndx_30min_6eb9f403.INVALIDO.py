import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k": (0.2, 2.0, "float"),
    "hold_bars": (2, 16, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _session_context(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    day = df.index.normalize()

    open_sesion = df.groupby(day)["open"].transform("first")
    bar_of_day = df.groupby(day).cumcount()
    bars_total = df.groupby(day)["close"].transform("count")
    bars_remaining = bars_total - bar_of_day - 1

    return atr, open_sesion, bar_of_day, bars_remaining


def indicators(df, atr_n, k, hold_bars, stop_atr):
    atr, open_sesion, bar_of_day, bars_remaining = _session_context(df, atr_n)
    threshold = open_sesion - k * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["open_sesion"] = open_sesion
    out["bar_of_day"] = bar_of_day.astype(float)
    out["bars_remaining"] = bars_remaining.astype(float)
    out["threshold"] = threshold
    return out


def generate_signals(df, atr_n, k, hold_bars, stop_atr):
    ind = indicators(df, atr_n, k, hold_bars, stop_atr)

    close = df["close"]
    low = df["low"]
    open_sesion = ind["open_sesion"]
    atr = ind["atr"]
    threshold = ind["threshold"]
    bar_of_day = ind["bar_of_day"]
    bars_remaining = ind["bars_remaining"]

    end_buffer_bars = 4  # ~2 horas en barras de 30min

    session_ok = (bar_of_day >= 2) & (bars_remaining >= end_buffer_bars)
    price_cond = (close < threshold) & (close > low)
    valid = atr.notna() & open_sesion.notna() & threshold.notna()

    raw_entry = (session_ok & price_cond & valid).fillna(False)

    n = len(df)
    close_arr = close.to_numpy()
    open_sesion_arr = open_sesion.to_numpy()
    atr_arr = atr.to_numpy()
    raw_entry_arr = raw_entry.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_bar
            hit_target = close_arr[i] >= open_sesion_arr[i]
            hit_stop = (not np.isnan(entry_atr)) and (
                close_arr[i] < entry_price - stop_atr * entry_atr
            )
            hit_time = bars_held >= hold_bars

            if hit_target or hit_stop or hit_time:
                exits[i] = True
                in_position = False
                entry_bar = -1
                entry_price = np.nan
                entry_atr = np.nan
                continue

        if (not in_position) and raw_entry_arr[i]:
            entries[i] = True
            in_position = True
            entry_bar = i
            entry_price = close_arr[i]
            entry_atr = atr_arr[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits