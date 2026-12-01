import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_slow": (40, 250, "int"),
    "lookback_fast": (5, 40, "int"),
    "pullback_bars": (3, 20, "int"),
    "consol_mult": (0.5, 3.0, "float"),
}


def indicators(df, lookback_slow, lookback_fast, pullback_bars, consol_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_fast = tr.rolling(lookback_fast).mean()

    sma_slow = close.rolling(lookback_slow).mean()
    momentum = close - close.shift(lookback_fast)

    window_high = high.shift(1).rolling(pullback_bars).max()
    window_low = low.shift(1).rolling(pullback_bars).min()
    window_range = window_high - window_low
    consol_threshold = consol_mult * atr_fast

    out = pd.DataFrame(
        {
            "sma_slow": sma_slow,
            "momentum": momentum,
            "atr_fast": atr_fast,
            "window_high": window_high,
            "window_low": window_low,
            "window_range": window_range,
            "consol_threshold": consol_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback_slow, lookback_fast, pullback_bars, consol_mult):
    ind = indicators(df, lookback_slow, lookback_fast, pullback_bars, consol_mult)
    close = df["close"]

    trend_ok = close > ind["sma_slow"]
    momentum_ok = ind["momentum"] > 0
    consolidation_ok = ind["window_range"] < ind["consol_threshold"]
    breakout_ok = close > ind["window_high"]

    entries = (trend_ok & momentum_ok & consolidation_ok & breakout_ok).fillna(False)

    exit_trend = close < ind["sma_slow"]
    exit_channel = close < ind["window_low"]
    exits = (exit_trend | exit_channel).fillna(False)

    return entries, exits