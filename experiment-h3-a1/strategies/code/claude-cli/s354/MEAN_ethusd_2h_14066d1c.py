import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pull_n": (5, 30, "int"),
    "atr_n": (7, 30, "int"),
    "atr_mult": (1.0, 4.0, "float"),
    "trend_n": (30, 150, "int"),
    "exit_n": (3, 20, "int"),
}


def indicators(df, pull_n, atr_n, atr_mult, trend_n, exit_n):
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
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    rolling_high = close.rolling(pull_n, min_periods=pull_n).max()
    drawdown_atr = (rolling_high - close) / atr

    trend_sma = close.rolling(trend_n, min_periods=trend_n).mean()
    exit_sma = close.rolling(exit_n, min_periods=exit_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rolling_high"] = rolling_high
    out["drawdown_atr"] = drawdown_atr
    out["trend_sma"] = trend_sma
    out["exit_sma"] = exit_sma
    out["atr_mult_threshold"] = atr_mult
    return out


def generate_signals(df, pull_n, atr_n, atr_mult, trend_n, exit_n):
    ind = indicators(df, pull_n, atr_n, atr_mult, trend_n, exit_n)
    close = df["close"]

    valid = ind["drawdown_atr"].notna() & ind["trend_sma"].notna()

    entries = (
        valid
        & (ind["drawdown_atr"] >= atr_mult)
        & (close > ind["trend_sma"])
    )

    trend_broken = ind["trend_sma"].notna() & (close < ind["trend_sma"])
    exit_recovered = ind["exit_sma"].notna() & (close > ind["exit_sma"])

    exits = exit_recovered | trend_broken
    exits = exits.fillna(False)
    entries = entries.fillna(False)

    return entries, exits