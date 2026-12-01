import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "persist_n": (3, 15, "int"),
    "atr_n": (10, 40, "int"),
}


def indicators(df, ma_n, persist_n, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    above_ma = close > ma
    persist_count = above_ma.rolling(persist_n).sum()
    persistent_above = persist_count >= persist_n

    tr_recent_mean = tr.rolling(persist_n).mean()
    tr_prior_mean = tr.rolling(atr_n).mean().shift(persist_n)
    expansion = tr_recent_mean > tr_prior_mean

    rolling_min_persist = low.rolling(persist_n).min()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["true_range"] = tr
    out["tr_recent_mean"] = tr_recent_mean
    out["tr_prior_mean"] = tr_prior_mean
    out["persist_count"] = persist_count
    out["persistent_above"] = persistent_above
    out["expansion"] = expansion
    out["rolling_min_persist"] = rolling_min_persist

    return out


def generate_signals(df, ma_n, persist_n, atr_n):
    ind = indicators(df, ma_n, persist_n, atr_n)
    close = df["close"]

    ma = ind["ma"]
    persistent_above = ind["persistent_above"]
    expansion = ind["expansion"]
    rolling_min_persist = ind["rolling_min_persist"]

    entry_condition = persistent_above & expansion
    entries = entry_condition.shift(1, fill_value=False)

    below_ma = close < ma
    below_recent_low = close < rolling_min_persist.shift(1)
    exit_condition = below_ma | below_recent_low
    exits = exit_condition.fillna(False)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits