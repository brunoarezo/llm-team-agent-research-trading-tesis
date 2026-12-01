import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "rank_n": (20, 120, "int"),
    "pct_low": (0.05, 0.5, "float"),
    "break_n": (5, 40, "int"),
    "max_hold_bars": (5, 60, "int"),
}


def indicators(df, atr_n, rank_n, pct_low, break_n, max_hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    def _pct_rank(x):
        return (x <= x[-1]).mean()

    atr_percentile = atr.rolling(rank_n).apply(_pct_rank, raw=True)

    prior_high = high.shift(1).rolling(break_n).max()
    ma_break = close.rolling(break_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_percentile"] = atr_percentile
    out["prior_high"] = prior_high
    out["ma_break"] = ma_break
    return out


def generate_signals(df, atr_n, rank_n, pct_low, break_n, max_hold_bars):
    ind = indicators(df, atr_n, rank_n, pct_low, break_n, max_hold_bars)

    compression = ind["atr_percentile"] <= pct_low
    breakout = df["close"] > ind["prior_high"]
    entries_raw = (compression & breakout).fillna(False)

    base_exit_raw = (df["close"] < ind["ma_break"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entries_arr = entries_raw.to_numpy()
    base_exit_arr = base_exit_raw.to_numpy()
    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if base_exit_arr[i] or bars_in_position >= max_hold_bars:
                exits_out[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_position = 0

    entries[:] = entries_out
    exits[:] = exits_out
    return entries, exits