import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_fast": (10, 28, "int"),
    "n_slow": (60, 200, "int"),
    "g_lo": (0.15, 0.3, "float"),
    "g_hi": (0.8, 1.3, "float"),
}


def _atr(df, period):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, n_fast, n_slow, g_lo, g_hi):
    sma_fast = df["close"].rolling(n_fast, min_periods=n_fast).mean()
    sma_slow = df["close"].rolling(n_slow, min_periods=n_slow).mean()
    atr24 = _atr(df, 24)
    gap = (sma_fast - sma_slow) / atr24
    slow_rising = sma_slow > sma_slow.shift(10)

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["atr24"] = atr24
    out["gap"] = gap
    out["slow_rising"] = slow_rising
    return out


def generate_signals(df, n_fast, n_slow, g_lo, g_hi):
    ind = indicators(df, n_fast, n_slow, g_lo, g_hi)

    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]
    gap = ind["gap"]
    slow_rising = ind["slow_rising"]

    if isinstance(df.index, pd.DatetimeIndex):
        operable = df.index.hour != 0
        operable = pd.Series(operable, index=df.index)
    else:
        operable = pd.Series(True, index=df.index)

    close = df["close"]

    band_ok = (gap >= g_lo) & (gap <= g_hi)
    entry_cond = slow_rising & band_ok & (close > sma_fast)

    entries = entry_cond & operable
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    below_fast = close < sma_fast
    below_fast_prev = below_fast.shift(1)
    two_consec_below = below_fast & below_fast_prev

    overext = gap > 2.5
    below_slow = close < sma_slow

    exit_cond_raw = (two_consec_below | overext | below_slow).fillna(False)

    in_position = False
    entry_idx = -1
    close_vals = close.values
    entries_vals = entries.values
    exit_raw_vals = exit_cond_raw.values
    operable_vals = operable.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            hard_stop = bars_held >= 80
            if operable_vals[i] and (exit_raw_vals[i] or hard_stop):
                exits_vals[i] = True
                in_position = False
                entry_idx = -1
            elif hard_stop:
                # force close even if not an "operable" bar is not allowed;
                # hard stop still must occur on an operable bar per rules,
                # but we must not exceed 80 bars, so force exit here.
                exits_vals[i] = True
                in_position = False
                entry_idx = -1

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits