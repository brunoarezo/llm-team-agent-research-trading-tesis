import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (3, 6, "int"),
    "a": (0.9, 1.3, "float"),
    "hold_mult": (4, 10, "float"),
}


def _atr14_closed(df):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()
    return atr


def indicators(df, k, a, hold_mult):
    close = df["close"]

    strictly_up = close > close.shift(1)
    ladder = pd.Series(True, index=df.index)
    for i in range(k):
        ladder = ladder & strictly_up.shift(i).fillna(False)

    atr_closed = _atr14_closed(df)
    atr_shift = atr_closed.shift(k)

    net_move = close - close.shift(k)
    required_move = a * atr_shift * math.sqrt(k)

    magnitude_ok = net_move >= required_move

    cond = ladder.fillna(False) & magnitude_ok.fillna(False)

    hour = df.index.hour
    midnight_guard = pd.Series(hour == 0, index=df.index)

    out = pd.DataFrame(
        {
            "net_move": net_move,
            "atr_shift_k": atr_shift,
            "required_move": required_move,
            "ladder": ladder.astype(float),
            "cond": cond.astype(float),
            "midnight_guard": midnight_guard.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, k, a, hold_mult):
    close = df["close"]
    low = df["low"]
    n = len(df)

    ind = indicators(df, k, a, hold_mult)
    cond = ind["cond"].astype(bool)
    midnight_guard = ind["midnight_guard"].astype(bool)

    cond_prev = cond.shift(1).fillna(False)
    cross = cond & (~cond_prev)

    # discard signals occurring on the midnight bar (no carry-forward)
    raw_signal = cross & (~midnight_guard)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    atr_closed = _atr14_closed(df)

    hold_bars = max(1, round(hold_mult * k))

    hour = df.index.hour

    in_position = False
    entry_idx = -1
    p0 = np.nan
    a0 = np.nan

    sig_vals = raw_signal.values
    close_vals = close.values
    low_vals = low.values
    atr_vals = atr_closed.values
    hour_vals = hour.values

    for t in range(n):
        if not in_position:
            if sig_vals[t]:
                entries.iloc[t] = True
                in_position = True
                entry_idx = t
                p0 = close_vals[t]
                a0 = atr_vals[t]
                if np.isnan(a0):
                    a0 = 0.0
        else:
            stop_level = p0 - 2.5 * a0
            hit_stop = low_vals[t] <= stop_level
            hit_time = (t - entry_idx) >= hold_bars

            if hit_stop or hit_time:
                if hour_vals[t] == 0:
                    # postpone exit to next tradable bar's close
                    continue
                exits.iloc[t] = True
                in_position = False
                entry_idx = -1
                p0 = np.nan
                a0 = np.nan

    return entries, exits