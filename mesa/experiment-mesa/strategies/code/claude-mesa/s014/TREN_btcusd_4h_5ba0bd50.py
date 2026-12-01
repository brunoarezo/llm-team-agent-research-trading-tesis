import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (24, 130, "int"),
    "p": (2, 5, "int"),
    "p_out": (2, 5, "int"),
}


def indicators(df, n, p, p_out):
    close = df["close"]
    m = max(1, round(n / 2))

    def rank_high(window, p):
        p = int(min(p, len(window)))
        if p < 1:
            return np.nan
        return np.sort(window.values)[-p]

    def rank_low(window, p_out):
        p_out = int(min(p_out, len(window)))
        if p_out < 1:
            return np.nan
        return np.sort(window.values)[p_out - 1]

    entry_level = close.rolling(window=n, min_periods=n).apply(
        lambda w: rank_high(w, p), raw=False
    ).shift(1)

    exit_level = close.rolling(window=m, min_periods=m).apply(
        lambda w: rank_low(w, p_out), raw=False
    ).shift(1)

    out = pd.DataFrame(index=df.index)
    out["entry_level"] = entry_level
    out["exit_level"] = exit_level
    out["close"] = close
    return out


def generate_signals(df, n, p, p_out):
    close = df["close"]
    ind = indicators(df, n, p, p_out)
    entry_level = ind["entry_level"]
    exit_level = ind["exit_level"]

    cycle_budget = 6 * n

    raw_entry = close > entry_level
    raw_exit = close < exit_level

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_midnight = pd.Series(False, index=df.index)
    try:
        is_midnight = (df.index.hour == 0)
        is_midnight = pd.Series(is_midnight, index=df.index)
    except Exception:
        is_midnight = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    pending_exit = False

    for i in range(n_bars):
        if not in_position:
            if raw_entry.iloc[i] and not bool(is_midnight.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                pending_exit = False
        else:
            bars_held = i - entry_idx
            cycle_hit = bars_held >= cycle_budget
            signal_exit = bool(raw_exit.iloc[i]) or pending_exit

            if signal_exit or cycle_hit:
                if bool(is_midnight.iloc[i]) and not cycle_hit:
                    pending_exit = True
                    continue
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                pending_exit = False

    return entries, exits