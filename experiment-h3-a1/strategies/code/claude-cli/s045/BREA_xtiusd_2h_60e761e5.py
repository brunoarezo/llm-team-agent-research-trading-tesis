import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "atr_n": (7, 30, "int"),
    "vol_pct": (20.0, 60.0, "float"),
    "exit_n": (5, 30, "int"),
    "max_hold": (10, 80, "int"),
}


def indicators(df, donchian_n, atr_n, vol_pct, exit_n, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    donchian_high = high.shift(1).rolling(donchian_n).max()
    donchian_low_exit = low.shift(1).rolling(exit_n).min()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    atr_prev = atr.shift(1)
    atr_rank_pct = atr_prev.rolling(250, min_periods=50).rank(pct=True) * 100.0

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["atr_rank_pct"] = atr_rank_pct
    return out


def generate_signals(df, donchian_n, atr_n, vol_pct, exit_n, max_hold):
    ind = indicators(df, donchian_n, atr_n, vol_pct, exit_n, max_hold)
    close = df["close"]
    low = df["low"]

    breakout = close > ind["donchian_high"]
    vol_contained = ind["atr_rank_pct"] <= vol_pct

    entries = (breakout & vol_contained).fillna(False)

    exit_channel = (close < ind["donchian_low_exit"]).fillna(False)

    entries_idx = np.flatnonzero(entries.to_numpy())
    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)
    exit_channel_arr = exit_channel.to_numpy()

    last_exit_covered = -1
    for start in entries_idx:
        if start <= last_exit_covered:
            continue
        limit = min(start + max_hold, n - 1)
        exit_pos = None
        for i in range(start + 1, limit + 1):
            if exit_channel_arr[i]:
                exit_pos = i
                break
        if exit_pos is None:
            exit_pos = limit
        exits_arr[exit_pos] = True
        last_exit_covered = exit_pos

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits