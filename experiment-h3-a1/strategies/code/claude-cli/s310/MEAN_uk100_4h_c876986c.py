import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_seq": (2, 6, "int"),
    "n_atr": (7, 30, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "k_vol": (1.1, 3.0, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n_seq, n_atr, k_atr, k_vol, hold_max):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    bearish = (close < open_).astype(int)
    seq_count = bearish.rolling(n_seq, min_periods=n_seq).sum()
    all_bearish = seq_count == n_seq

    seq_return = close - close.shift(n_seq)
    seq_high = high.rolling(n_seq, min_periods=n_seq).max()

    vol_avg = volume.rolling(n_atr, min_periods=n_atr).mean()
    vol_ratio = volume / vol_avg

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["seq_return"] = seq_return
    out["seq_return_threshold"] = -k_atr * atr
    out["all_bearish"] = all_bearish
    out["seq_high"] = seq_high
    out["vol_ratio"] = vol_ratio
    out["vol_ratio_threshold"] = k_vol
    return out


def generate_signals(df, n_seq, n_atr, k_atr, k_vol, hold_max):
    ind = indicators(df, n_seq, n_atr, k_atr, k_vol, hold_max)

    cond_seq = ind["all_bearish"]
    cond_return = ind["seq_return"] < ind["seq_return_threshold"]
    cond_vol = ind["vol_ratio"] > ind["vol_ratio_threshold"]

    entries = (cond_seq & cond_return & cond_vol).fillna(False)

    close = df["close"]
    seq_high = ind["seq_high"]

    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    seq_high_vals = seq_high.to_numpy()
    n = len(df)

    for idx in entry_idx:
        limit = min(idx + hold_max, n - 1)
        exit_pos = None
        for j in range(idx + 1, limit + 1):
            if close_vals[j] > seq_high_vals[idx]:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits