import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "pct_umbral": (0.05, 0.45, "float"),
    "lookback": (100, 300, "int"),
    "sma_n": (20, 100, "int"),
    "max_hold": (5, 40, "int"),
}


def indicators(df, atr_n, pct_umbral, lookback, sma_n, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_threshold = atr.rolling(lookback, min_periods=lookback).quantile(pct_umbral)
    atr_median = atr.rolling(lookback, min_periods=lookback).median()
    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_threshold": atr_threshold,
            "atr_median": atr_median,
            "sma": sma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, pct_umbral, lookback, sma_n, max_hold):
    ind = indicators(df, atr_n, pct_umbral, lookback, sma_n, max_hold)
    atr = ind["atr"]
    atr_threshold = ind["atr_threshold"]
    atr_median = ind["atr_median"]
    sma = ind["sma"]
    close = df["close"]

    valid = atr.notna() & atr_threshold.notna() & atr_median.notna() & sma.notna()

    compression = atr < atr_threshold
    bullish = close > sma
    candidate_entry = (compression & bullish & valid).fillna(False).to_numpy()

    expansion = (atr > atr_median).fillna(False)
    expansion = (expansion & valid).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if expansion[i] or bars_held >= max_hold:
                exits[i] = True
                in_position = False
                bars_held = 0
                continue
        if (not in_position) and candidate_entry[i]:
            entries[i] = True
            in_position = True
            bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s