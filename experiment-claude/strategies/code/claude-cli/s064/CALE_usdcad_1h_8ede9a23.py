import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "n_ma": (10, 100, "float"),
    "hold_bars": (2, 24, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def indicators(df, hora_entrada, n_ma, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    n = int(round(n_ma))
    n = max(n, 2)

    ma = close.rolling(window=n, min_periods=n).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=n, min_periods=n).mean()

    dow = df.index.dayofweek
    hour = df.index.hour

    is_thursday_hour = pd.Series(
        (dow == 3) & (hour == int(round(hora_entrada))),
        index=df.index,
    )

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["is_thursday_entry_hour"] = is_thursday_hour.astype(float)
    out["dow"] = dow
    out["hour"] = hour

    return out


def generate_signals(df, hora_entrada, n_ma, hold_bars, stop_atr):
    close = df["close"]
    n_bars = len(df)

    ind = indicators(df, hora_entrada, n_ma, hold_bars, stop_atr)
    ma = ind["ma"]
    atr = ind["atr"]
    is_entry_hour = ind["is_thursday_entry_hour"].astype(bool)

    hold = int(round(hold_bars))
    hold = max(hold, 1)

    valid = ma.notna() & atr.notna()
    raw_entries = is_entry_hour & valid & (close > ma)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    open_bar = -1
    open_entry_atr = np.nan

    close_vals = close.values
    atr_vals = atr.values
    raw_entries_vals = raw_entries.values

    for i in range(n_bars):
        if open_bar == -1:
            if raw_entries_vals[i]:
                entries.iloc[i] = True
                open_bar = i
                open_entry_atr = atr_vals[i]
        else:
            bars_since_entry = i - open_bar
            entry_price = close_vals[open_bar]
            floating_pl = close_vals[i] - entry_price
            stop_hit = False
            if not np.isnan(open_entry_atr):
                stop_hit = floating_pl < -stop_atr * open_entry_atr

            time_exit = bars_since_entry >= hold

            if stop_hit or time_exit:
                exits.iloc[i] = True
                open_bar = -1
                open_entry_atr = np.nan

    return entries, exits