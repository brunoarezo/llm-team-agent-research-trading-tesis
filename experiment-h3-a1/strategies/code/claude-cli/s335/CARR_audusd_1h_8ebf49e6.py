import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_ma": (10, 40, "int"),
    "slow_ma": (60, 200, "int"),
    "breakout_bars": (10, 60, "int"),
    "hold_bars": (12, 96, "int"),
    "atr_period": (7, 28, "int"),
}


def indicators(df, fast_ma, slow_ma, breakout_bars, hold_bars, atr_period):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_fast = close.rolling(fast_ma).mean()
    sma_slow = close.rolling(slow_ma).mean()

    half = max(int(slow_ma // 2), 1)
    sma_slow_past = sma_slow.shift(half)

    prior_high = high.shift(1).rolling(breakout_bars).max()
    prior_low = low.shift(1).rolling(breakout_bars).min()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period).mean()
    atr_median200 = atr.rolling(200).median()

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["sma_slow_past"] = sma_slow_past
    out["prior_high"] = prior_high
    out["prior_low"] = prior_low
    out["atr"] = atr
    out["atr_median200"] = atr_median200
    return out


def generate_signals(df, fast_ma, slow_ma, breakout_bars, hold_bars, atr_period):
    ind = indicators(df, fast_ma, slow_ma, breakout_bars, hold_bars, atr_period)
    close = df["close"]

    trend_up = (ind["sma_fast"] > ind["sma_slow"]) & (
        ind["sma_slow"] > ind["sma_slow_past"]
    )
    continuation = close > ind["prior_high"]
    cost_filter = ind["atr"] > ind["atr_median200"]

    entries = (trend_up & continuation & cost_filter).fillna(False)

    cross_below_fast = close < ind["sma_fast"]
    structure_break = close < ind["prior_low"]

    valid = pd.Series(np.arange(len(df)), index=df.index)
    entry_idx = pd.Series(np.where(entries.values, valid.values, np.nan), index=df.index)
    entry_idx_ffill = entry_idx.ffill()
    bars_since_entry = valid - entry_idx_ffill
    time_exit = entries.copy()
    time_exit[:] = False
    has_entry = entry_idx_ffill.notna()
    time_exit = has_entry & (bars_since_entry >= hold_bars)

    exits = (time_exit | cross_below_fast.fillna(False) | structure_break.fillna(False))
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits