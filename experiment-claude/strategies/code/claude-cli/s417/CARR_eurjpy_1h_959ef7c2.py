import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_slow": (50, 350, "int"),
    "pullback_bars": (5, 40, "int"),
    "atr_mult": (0.3, 2.5, "float"),
    "hold_bars": (12, 96, "int"),
}


def indicators(df, ma_slow, pullback_bars, atr_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(ma_slow, min_periods=ma_slow).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    rolling_max = high.rolling(pullback_bars, min_periods=pullback_bars).max()
    pullback = rolling_max - close

    threshold = atr_mult * atr

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["rolling_max"] = rolling_max
    out["pullback"] = pullback
    out["threshold"] = threshold
    out["above_sma"] = close > sma
    out["shallow_pullback"] = pullback < threshold
    return out


def generate_signals(df, ma_slow, pullback_bars, atr_mult, hold_bars):
    ind = indicators(df, ma_slow, pullback_bars, atr_mult, hold_bars)
    close = df["close"]

    long_condition = ind["above_sma"] & ind["shallow_pullback"]
    below_sma = close < ind["sma"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    valid = ~(ind["sma"].isna() | ind["atr"].isna() | ind["rolling_max"].isna())

    for i in range(n):
        if not in_position:
            if valid.iloc[i] and bool(long_condition.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            exit_time = bars_in_trade >= hold_bars
            exit_trend = bool(below_sma.iloc[i]) if not pd.isna(below_sma.iloc[i]) else False
            if exit_trend or exit_time:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits