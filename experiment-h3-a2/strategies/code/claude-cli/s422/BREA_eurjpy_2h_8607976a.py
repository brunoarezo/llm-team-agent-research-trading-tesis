import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_atr": (0.3, 2.0, "float"),
    "atr_bars": (10, 40, "int"),
    "conf_bars": (3, 25, "int"),
    "trend_filter": (30, 220, "int"),
    "exit_bars": (4, 25, "int"),
}


def indicators(df, k_atr, atr_bars, conf_bars, trend_filter, exit_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_bars, min_periods=atr_bars).mean()

    bar_expansion = close - open_
    expansion_in_atr = bar_expansion / atr

    prior_high = high.shift(1).rolling(conf_bars, min_periods=conf_bars).max()
    prior_low = low.shift(1).rolling(exit_bars, min_periods=exit_bars).min()

    trend_ma = close.rolling(trend_filter, min_periods=trend_filter).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["expansion_in_atr"] = expansion_in_atr
    out["prior_high"] = prior_high
    out["prior_low"] = prior_low
    out["trend_ma"] = trend_ma
    out["k_atr_threshold"] = k_atr
    return out


def generate_signals(df, k_atr, atr_bars, conf_bars, trend_filter, exit_bars):
    ind = indicators(df, k_atr, atr_bars, conf_bars, trend_filter, exit_bars)
    close = df["close"]

    valid = (
        ind["atr"].notna()
        & ind["prior_high"].notna()
        & ind["prior_low"].notna()
        & ind["trend_ma"].notna()
    )

    entries = (
        (ind["expansion_in_atr"] > k_atr)
        & (close > ind["prior_high"])
        & (close > ind["trend_ma"])
        & valid
    )

    exits = (close < ind["prior_low"]) & ind["prior_low"].notna()

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits