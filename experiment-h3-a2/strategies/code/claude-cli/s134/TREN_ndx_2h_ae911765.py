import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_len": (20, 120, "int"),
    "atr_n": (7, 28, "int"),
    "look": (5, 20, "int"),
    "pull_min": (0.1, 0.8, "float"),
    "pull_max": (0.8, 2.0, "float"),
}

TP_ATR = 2.0
HOLD_MAX = 40


def indicators(df, ma_len, atr_n, look, pull_min, pull_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(ma_len, min_periods=ma_len).mean()

    shift_n = max(1, ma_len // 4)
    sma_prev = sma.shift(shift_n)
    sma_rising = sma > sma_prev

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    close_prev = close.shift(1)
    rolling_max_close = close_prev.rolling(look, min_periods=look).max()

    pullback_atr = (rolling_max_close - close) / atr

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["sma_prev"] = sma_prev
    out["sma_rising"] = sma_rising
    out["atr"] = atr
    out["rolling_max_close"] = rolling_max_close
    out["pullback_atr"] = pullback_atr
    out["uptrend"] = close > sma
    out["shallow_pullback"] = (pullback_atr >= pull_min) & (pullback_atr <= pull_max)

    return out


def generate_signals(df, ma_len, atr_n, look, pull_min, pull_max):
    close = df["close"]

    ind = indicators(df, ma_len, atr_n, look, pull_min, pull_max)

    valid = ind["sma"].notna() & ind["sma_prev"].notna() & ind["atr"].notna() & ind["rolling_max_close"].notna()

    entry_condition = ind["uptrend"] & ind["sma_rising"] & ind["shallow_pullback"] & valid
    entries = entry_condition.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    close_vals = close.values
    sma_vals = ind["sma"].values
    atr_vals = ind["atr"].values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            price = close_vals[i]
            sma_i = sma_vals[i]

            tp_hit = (not np.isnan(entry_atr)) and price >= entry_price + TP_ATR * entry_atr
            regime_break = (not np.isnan(sma_i)) and price < sma_i
            time_stop = bars_held >= HOLD_MAX

            if tp_hit or regime_break or time_stop:
                exits_vals[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0
        else:
            if entries_vals[i]:
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                bars_held = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits