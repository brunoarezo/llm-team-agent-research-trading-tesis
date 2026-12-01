import pandas as pd
import numpy as np

PARAM_SPACE = {
    "m": (80, 220, "int"),
    "n": (7, 25, "int"),
    "d": (0.4, 1.4, "float"),
    "h": (3, 10, "int"),
}


def indicators(df, m, n, d, h):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_m = close.rolling(m).mean()

    rolling_high_n = high.rolling(n).max()
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_n = tr.rolling(n).mean()

    dist_to_high = rolling_high_n - close
    threshold = d * atr_n

    out = pd.DataFrame(
        {
            "sma_m": sma_m,
            "rolling_high_n": rolling_high_n,
            "atr_n": atr_n,
            "dist_to_high": dist_to_high,
            "threshold": threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, m, n, d, h):
    close = df["close"]

    ind = indicators(df, m, n, d, h)

    sma_m_prev = ind["sma_m"].shift(1)
    close_prev = close.shift(1)

    uptrend_prev = close_prev > sma_m_prev

    rolling_high_n_prev = ind["rolling_high_n"].shift(1)
    atr_n_prev = ind["atr_n"].shift(1)

    pullback = (rolling_high_n_prev - close) >= (d * atr_n_prev)

    falling = close < close_prev

    entries = uptrend_prev & pullback & falling
    entries = entries.fillna(False)

    entry_level = rolling_high_n_prev.where(entries)
    entry_level_held = entry_level.ffill()

    entry_idx = pd.Series(np.where(entries, np.arange(len(df)), np.nan), index=df.index)
    entry_idx_held = entry_idx.ffill()
    bars_idx = np.arange(len(df))
    bars_since_entry = bars_idx - entry_idx_held.values
    bars_since_entry = pd.Series(bars_since_entry, index=df.index)

    exit_breakout = close > entry_level_held
    exit_time = bars_since_entry >= h
    exit_trend = close < ind["sma_m"]

    exits = exit_breakout | exit_time | exit_trend
    exits = exits.fillna(False) & entry_idx_held.notna()

    return entries, exits