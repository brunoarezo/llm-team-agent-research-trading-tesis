import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 21, "int"),
    "lookback": (30, 100, "int"),
    "percentil_pct": (15.0, 40.0, "float"),
    "persist_n": (2, 10, "int"),
    "hold_max": (10, 60, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, atr_n, lookback, percentil_pct, persist_n, hold_max):
    atr_n = int(atr_n)
    lookback = int(lookback)
    persist_n = int(persist_n)
    hold_max = int(hold_max)

    tr = _true_range(df)
    atr = tr.ewm(alpha=1.0 / atr_n, min_periods=atr_n, adjust=False).mean()

    q = percentil_pct / 100.0
    atr_threshold = atr.rolling(lookback, min_periods=lookback).quantile(q)
    atr_mean = atr.rolling(lookback, min_periods=lookback).mean()
    close_mean = df["close"].rolling(lookback, min_periods=lookback).mean()

    is_compressed = atr < atr_threshold
    compression_streak = is_compressed.astype(int).groupby(
        (~is_compressed).cumsum()
    ).cumsum()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_threshold"] = atr_threshold
    out["atr_mean"] = atr_mean
    out["close_mean"] = close_mean
    out["compression_streak"] = compression_streak
    out["is_compressed"] = is_compressed
    return out


def generate_signals(df, atr_n, lookback, percentil_pct, persist_n, hold_max):
    persist_n = int(persist_n)
    hold_max = int(hold_max)

    ind = indicators(df, atr_n, lookback, percentil_pct, persist_n, hold_max)

    sustained_compression = ind["compression_streak"] >= persist_n
    above_mean = df["close"] > ind["close_mean"]

    valid = ind["atr"].notna() & ind["atr_threshold"].notna() & ind["close_mean"].notna()

    entries = sustained_compression & above_mean & valid
    entries = entries.fillna(False)

    expansion = (ind["atr"] > ind["atr_mean"]) & ind["atr_mean"].notna()

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())
    expansion_arr = expansion.to_numpy()

    for pos in entry_positions:
        exit_pos = None
        limit = min(pos + hold_max, n - 1)
        for j in range(pos + 1, limit + 1):
            if expansion_arr[j]:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit
        exits.iloc[exit_pos] = True

    return entries, exits