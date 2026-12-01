import numpy as np
import pandas as pd

PARAM_SPACE = {
    "m": (5, 40, "int"),
    "q": (10, 70, "int"),
    "J": (2, 8, "int"),
    "hold": (10, 50, "int"),
}


def _efficiency_ratio(close, window):
    """Kaufman-style efficiency ratio of a block of `window` closes ending
    at each bar: |close[e]-close[e-window+1]| / sum(|close[i]-close[i-1]|)."""
    diffs_abs = close.diff().abs()
    denom = diffs_abs.rolling(window - 1).sum()
    numer = (close - close.shift(window - 1)).abs()
    with np.errstate(divide="ignore", invalid="ignore"):
        er = numer / denom
    er = er.replace([np.inf, -np.inf], np.nan)
    return er


def indicators(df, m, q, J, hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # median of recent block R (m bars ending at t, inclusive)
    median_R = close.rolling(m).median()

    # efficiency ratio of a generic q-bar block ending at each bar `e`
    er_q = _efficiency_ratio(close, q)

    # block A ends at bar t-m -> shift the "ending at e" series by m
    ef_A = er_q.shift(m)
    max_A = close.rolling(q).max().shift(m)
    min_A = close.rolling(q).min().shift(m)

    # J-1 disjoint blocks of q bars immediately preceding A (each q further back)
    if J > 1:
        prev_ers = [er_q.shift(m + k * q) for k in range(1, J)]
        ef_min_others = pd.concat(prev_ers, axis=1).min(axis=1)
    else:
        ef_min_others = pd.Series(np.inf, index=df.index)

    # ATR(100) for the structural stop
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr100 = tr.rolling(100).mean()

    out = pd.DataFrame(
        {
            "median_R": median_R,
            "max_A": max_A,
            "min_A": min_A,
            "ef_A": ef_A,
            "ef_min_others": ef_min_others,
            "atr100": atr100,
        },
        index=df.index,
    )
    return out


def generate_signals(df, m, q, J, hold):
    n = len(df)
    close = df["close"].values
    hours = np.asarray(df.index.hour)

    ind = indicators(df, m, q, J, hold)
    median_R = ind["median_R"].values
    max_A = ind["max_A"].values
    min_A = ind["min_A"].values
    ef_A = ind["ef_A"].values
    ef_min_others = ind["ef_min_others"].values
    atr100 = ind["atr100"].values

    condA = median_R > max_A
    condB = ef_A < ef_min_others
    raw_signal = condA & condB
    raw_signal = np.where(np.isnan(median_R) | np.isnan(max_A) | np.isnan(ef_A) | np.isnan(ef_min_others),
                           False, raw_signal)

    hold_eff = int(min(hold, 70))

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Map: execution bar index -> originating decision bar index (for midnight
    # postponement of entries). A decision at midnight is postponed one bar.
    signal_source = np.full(n, -1, dtype=int)
    for t in range(n):
        if raw_signal[t]:
            texec = t if hours[t] != 0 else min(t + 1, n - 1)
            if signal_source[texec] == -1:
                signal_source[texec] = t

    in_position = False
    stop_level = 0.0
    target_exit = -1

    i = 0
    while i < n:
        if not in_position:
            src = signal_source[i]
            if src != -1:
                entries[i] = True
                in_position = True
                stop_level = min_A[src] - 1.0 * atr100[src]
                target_exit = min(i + hold_eff, n - 1)
                target_exit = min(target_exit, i + 70)
                target_exit = min(target_exit, n - 1)
        else:
            stop_hit = close[i] < stop_level
            hold_hit = i >= target_exit
            if stop_hit or hold_hit:
                exec_idx = i if hours[i] != 0 else min(i + 1, n - 1)
                exits[exec_idx] = True
                in_position = False
                stop_level = 0.0
                target_exit = -1
                if exec_idx > i:
                    i = exec_idx
        i += 1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits