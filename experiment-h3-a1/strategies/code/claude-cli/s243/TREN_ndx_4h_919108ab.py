import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (20, 100, "int"),
    "slope_n": (5, 25, "int"),
    "pullback_n": (5, 30, "int"),
    "depth_min": (0.1, 1.0, "float"),
    "depth_max": (1.0, 3.0, "float"),
}


def indicators(df, trend_n, slope_n, pullback_n, depth_min, depth_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_n).mean()
    sma_trend_slope = sma_trend - sma_trend.shift(slope_n)

    prev_high = high.rolling(pullback_n).max()
    prev_high_ref = prev_high.shift(1)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    pullback_dist = prev_high_ref - close
    pullback_atr = pullback_dist / atr14

    uptrend = (close > sma_trend) & (sma_trend_slope > 0)
    bullish_bar = close > df["open"]

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "sma_trend_slope": sma_trend_slope,
            "prev_high_ref": prev_high_ref,
            "atr14": atr14,
            "pullback_dist": pullback_dist,
            "pullback_atr": pullback_atr,
            "uptrend": uptrend.astype(float),
            "bullish_bar": bullish_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_n, slope_n, pullback_n, depth_min, depth_max):
    ind = indicators(df, trend_n, slope_n, pullback_n, depth_min, depth_max)

    valid = ind["pullback_atr"].notna() & ind["sma_trend_slope"].notna()

    depth_ok = (ind["pullback_atr"] >= depth_min) & (ind["pullback_atr"] <= depth_max)

    entries = (
        (ind["uptrend"] > 0)
        & depth_ok
        & (ind["bullish_bar"] > 0)
        & valid
    ).fillna(False)

    breakout_exit = df["close"] > ind["prev_high_ref"]
    structure_exit = df["close"] < ind["sma_trend"]

    exits = (breakout_exit | structure_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits