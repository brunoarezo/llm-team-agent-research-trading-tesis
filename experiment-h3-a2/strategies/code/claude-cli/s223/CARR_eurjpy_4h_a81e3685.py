import numpy as np
import pandas as pd

PARAM_SPACE = {
    "sma_slow": (30, 120, "int"),
    "lookback": (5, 30, "int"),
    "pull_atr": (0.8, 2.5, "float"),
    "hold_bars": (5, 40, "int"),
    "atr_period": (7, 28, "int"),
}


def indicators(df, sma_slow, lookback, pull_atr, hold_bars, atr_period):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(sma_slow, min_periods=sma_slow).mean()
    slope_win = max(int(sma_slow // 2), 2)
    sma_slope = sma - sma.shift(slope_win)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    rolling_high = high.rolling(lookback, min_periods=lookback).max().shift(1)

    pullback_price = rolling_high - close
    pullback_atr = pullback_price / atr.replace(0, np.nan)

    above_sma = close > sma

    out = pd.DataFrame(
        {
            "sma_slow": sma,
            "sma_slope": sma_slope,
            "atr": atr,
            "rolling_high": rolling_high,
            "pullback_price": pullback_price,
            "pullback_atr": pullback_atr,
            "above_sma": above_sma.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, sma_slow, lookback, pull_atr, hold_bars, atr_period):
    ind = indicators(df, sma_slow, lookback, pull_atr, hold_bars, atr_period)
    close = df["close"]

    structure_up = close > ind["sma_slow"]
    slope_up = ind["sma_slope"] > 0
    shallow_pullback = (ind["pullback_atr"] >= 0.3) & (ind["pullback_atr"] <= pull_atr)

    valid = ind["sma_slow"].notna() & ind["atr"].notna() & ind["rolling_high"].notna()

    entries = structure_up & slope_up & shallow_pullback & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    structure_break = (close < ind["sma_slow"]).fillna(False)

    entry_idx = np.flatnonzero(entries.to_numpy())
    exit_arr = np.zeros(n, dtype=bool)
    struct_break_arr = structure_break.to_numpy()

    in_position = False
    entry_i = -1
    for i in range(n):
        if not in_position and entries.iloc[i]:
            in_position = True
            entry_i = i
            continue
        if in_position:
            time_up = (i - entry_i) >= hold_bars
            if struct_break_arr[i] or time_up:
                exit_arr[i] = True
                in_position = False

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits