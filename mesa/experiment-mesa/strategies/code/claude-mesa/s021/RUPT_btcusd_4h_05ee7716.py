import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (4, 6, "int"),
    "a": (1.2, 2.1, "float"),
    "hold_mult": (3, 5, "int"),
}


def _atr14_lagged_k(df, k):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()
    # ATR(t) debe usar solo barras cerradas hasta t-k inclusive
    return atr.shift(k)


def indicators(df, k, a, hold_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    A = _atr14_lagged_k(df, k)

    H = high.shift(1).rolling(window=k, min_periods=k).max()
    Lo = low.shift(1).rolling(window=k, min_periods=k).min()
    R = H - Lo

    bar_range = high - low

    compressed = R <= (a * A * math.sqrt(k))
    expanded = bar_range >= (a * A)
    breakout = close > H

    cond = compressed & expanded & breakout

    out = pd.DataFrame(index=df.index)
    out["A"] = A
    out["H"] = H
    out["Lo"] = Lo
    out["R"] = R
    out["bar_range"] = bar_range
    out["compressed"] = compressed
    out["expanded"] = expanded
    out["breakout"] = breakout
    out["cond"] = cond
    return out


def generate_signals(df, k, a, hold_mult):
    ind = indicators(df, k, a, hold_mult)
    cond = ind["cond"].fillna(False)
    A = ind["A"]

    cond_prev = cond.shift(1).fillna(False)

    is_midnight = df.index.hour == 0

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    position_open = False
    entry_idx = None
    P0 = None
    A0 = None
    hold_bars = None

    close_arr = df["close"].values
    low_arr = df["low"].values
    A_arr = A.values
    cond_arr = cond.values
    cond_prev_arr = cond_prev.values
    midnight_arr = is_midnight

    for t in range(n):
        if not position_open:
            if cond_arr[t] and not cond_prev_arr[t] and not midnight_arr[t]:
                if not np.isnan(A_arr[t]):
                    entries.iloc[t] = True
                    position_open = True
                    entry_idx = t
                    P0 = close_arr[t]
                    A0 = A_arr[t]
                    hold_bars = round(hold_mult * k)
        else:
            stop_hit = low_arr[t] <= (P0 - 2.5 * A0)
            time_hit = (t - entry_idx) >= hold_bars
            should_exit = stop_hit or time_hit
            if should_exit:
                if midnight_arr[t]:
                    # diferir salida a la siguiente barra operable
                    continue
                exits.iloc[t] = True
                position_open = False
                entry_idx = None
                P0 = None
                A0 = None
                hold_bars = None

    return entries, exits