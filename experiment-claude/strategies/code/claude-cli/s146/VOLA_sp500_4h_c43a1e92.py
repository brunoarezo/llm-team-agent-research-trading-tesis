import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "look_l": (30, 150, "int"),
    "pct_q": (5.0, 40.0, "float"),
    "break_n": (5, 30, "int"),
    "hold_h": (2, 20, "int"),
}


def indicators(df, atr_n, look_l, pct_q, break_n, hold_h):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n).mean()

    atr_percentile_rank = atr.rolling(look_l).apply(
        lambda x: (x < x[-1]).sum() / (len(x) - 1) * 100 if len(x) > 1 else np.nan,
        raw=True,
    )

    breakout_high = high.shift(1).rolling(break_n).max()
    breakdown_low = low.shift(1).rolling(break_n).min()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_percentile_rank"] = atr_percentile_rank
    out["breakout_high"] = breakout_high
    out["breakdown_low"] = breakdown_low
    return out


def generate_signals(df, atr_n, look_l, pct_q, break_n, hold_h):
    ind = indicators(df, atr_n, look_l, pct_q, break_n, hold_h)

    contraction = ind["atr_percentile_rank"] <= pct_q
    breakout = df["close"] > ind["breakout_high"]

    entries = (contraction & breakout).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = df["close"].to_numpy()
    breakdown_vals = ind["breakdown_low"].to_numpy()

    active_until = -1
    for i in range(n):
        if i <= active_until:
            continue
        if i not in entry_idx:
            continue

        exit_i = None
        time_exit_i = min(i + hold_h, n - 1)
        for j in range(i + 1, time_exit_i + 1):
            bd = breakdown_vals[j]
            if not np.isnan(bd) and close_vals[j] < bd:
                exit_i = j
                break

        if exit_i is None:
            exit_i = time_exit_i

        exits.iloc[exit_i] = True
        active_until = exit_i

    return entries, exits