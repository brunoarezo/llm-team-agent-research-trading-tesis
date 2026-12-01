import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 25, "int"),
    "atr_mult": (1.2, 2.8, "float"),
    "sma_fast": (10, 35, "int"),
    "trend_n": (80, 250, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, atr_n, atr_mult, sma_fast, trend_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n).mean().shift(1)

    sma_short = close.rolling(sma_fast).mean()
    sma_trend = close.rolling(trend_n).mean()

    bearish_close = close < close.shift(1)
    two_bearish = bearish_close & bearish_close.shift(1).fillna(False)

    expansion = tr > (atr * atr_mult)

    below_fast = close < sma_short
    above_trend = close > sma_trend

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["sma_fast"] = sma_short
    out["sma_trend"] = sma_trend
    out["two_bearish_closes"] = two_bearish
    out["expansion_flag"] = expansion
    out["below_fast_flag"] = below_fast
    out["above_trend_flag"] = above_trend
    return out


def generate_signals(df, atr_n, atr_mult, sma_fast, trend_n, hold_max):
    ind = indicators(df, atr_n, atr_mult, sma_fast, trend_n, hold_max)
    close = df["close"]

    setup = (
        ind["two_bearish_closes"]
        & ind["expansion_flag"]
        & ind["below_fast_flag"]
        & ind["above_trend_flag"]
    )
    setup = setup.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if setup.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            sma_val = ind["sma_fast"].iloc[i]
            cross_up = (not np.isnan(sma_val)) and (close.iloc[i] > sma_val)
            if cross_up or bars_in_trade >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits