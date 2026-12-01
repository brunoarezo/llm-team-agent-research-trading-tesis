import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (60, 200, "int"),
    "pull_n": (5, 30, "int"),
    "atr_n": (7, 30, "int"),
    "contract_mult": (0.5, 1.0, "float"),
    "max_hold": (3, 20, "int"),
}


def indicators(df, trend_n, pull_n, atr_n, contract_mult, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_n).mean()
    sma_pull = close.rolling(pull_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n).mean()

    window_len = max(atr_n * 4, atr_n + 1)
    atr_median = atr.rolling(window_len).median()

    contraction_threshold = contract_mult * atr_median

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_pull"] = sma_pull
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["contraction_threshold"] = contraction_threshold
    out["uptrend"] = close > sma_trend
    out["pullback"] = close < sma_pull
    out["contraction"] = atr < contraction_threshold
    return out


def generate_signals(df, trend_n, pull_n, atr_n, contract_mult, max_hold):
    ind = indicators(df, trend_n, pull_n, atr_n, contract_mult, max_hold)
    close = df["close"]

    entries = ind["uptrend"] & ind["pullback"] & ind["contraction"]
    entries = entries.fillna(False)

    pullback_resolved = close > ind["sma_pull"]
    pullback_resolved = pullback_resolved.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_vals = entries.values
    resolved_vals = pullback_resolved.values
    exit_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if resolved_vals[i] or bars_held >= max_hold:
                exit_vals[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_vals[i]:
                in_position = True
                bars_held = 0

    exits = pd.Series(exit_vals, index=df.index)

    return entries, exits