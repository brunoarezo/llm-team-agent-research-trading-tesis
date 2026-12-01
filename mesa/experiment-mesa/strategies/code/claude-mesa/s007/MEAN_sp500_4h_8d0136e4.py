import pandas as pd
import numpy as np

PARAM_SPACE = {
    "q_drift": (0.05, 0.35, "float"),
    "n_night": (2, 4, "int"),
    "stop_atr": (0.5, 2.5, "float"),
}

_RANK_WINDOW = 250
_ATR_WINDOW = 12


def indicators(df, q_drift, n_night, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    hour = df.index.hour
    is_12 = pd.Series(hour == 12, index=df.index)

    shift_k = int(n_night) - 1
    ref_close = close.shift(shift_k)
    D_raw = close / ref_close - 1.0
    D = D_raw.where(is_12)

    idx_12 = df.index[is_12.values]
    vals_12 = D.loc[idx_12].values
    n = len(vals_12)

    ranks_12 = np.full(n, np.nan)
    for i in range(_RANK_WINDOW, n):
        hist = vals_12[i - _RANK_WINDOW:i]
        ranks_12[i] = np.mean(hist < vals_12[i])

    rank_D = pd.Series(np.nan, index=df.index)
    rank_D.loc[idx_12] = ranks_12

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(_ATR_WINDOW).mean()

    out = pd.DataFrame(index=df.index)
    out["D"] = D
    out["rank_D"] = rank_D
    out["atr"] = atr
    return out


def generate_signals(df, q_drift, n_night, stop_atr):
    ind = indicators(df, q_drift, n_night, stop_atr)

    hour = df.index.hour
    is_16 = pd.Series(hour == 16, index=df.index)
    is_20 = pd.Series(hour == 20, index=df.index)

    rank_D = ind["rank_D"]
    atr = ind["atr"]

    signal_12 = (rank_D <= q_drift).fillna(False)
    signal_shifted = signal_12.shift(1).fillna(False).astype(bool)

    entries = (signal_shifted & is_16).fillna(False).astype(bool)

    entry_price = df["open"].where(entries)
    atr_at_entry = atr.shift(1).where(entries)
    stop_level = entry_price - stop_atr * atr_at_entry

    stop_hit = entries & (df["low"] <= stop_level)
    stop_hit = stop_hit.fillna(False).astype(bool)

    entries_prev = entries.shift(1).fillna(False).astype(bool)
    stop_hit_prev = stop_hit.shift(1).fillna(False).astype(bool)

    exit_normal = entries_prev & is_20 & (~stop_hit_prev)

    exits = (stop_hit | exit_normal).fillna(False).astype(bool)

    return entries, exits