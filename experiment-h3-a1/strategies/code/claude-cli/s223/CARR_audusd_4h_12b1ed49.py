import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (30, 120, "int"),
    "fast_n": (3, 15, "int"),
    "slow_n": (10, 40, "int"),
    "look_n": (5, 30, "int"),
    "pull_atr": (0.3, 2.5, "float"),
}


def indicators(df, sma_n, fast_n, slow_n, look_n, pull_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(sma_n, min_periods=sma_n).mean()
    sma_fast = close.rolling(fast_n, min_periods=fast_n).mean()
    sma_slow = close.rolling(slow_n, min_periods=slow_n).mean()

    rolling_high = high.rolling(look_n, min_periods=look_n).max()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    pullback_depth = rolling_high - close
    pullback_limit = pull_atr * atr14

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["rolling_high"] = rolling_high
    out["atr14"] = atr14
    out["pullback_depth"] = pullback_depth
    out["pullback_limit"] = pullback_limit
    return out


def generate_signals(df, sma_n, fast_n, slow_n, look_n, pull_atr):
    close = df["close"]
    ind = indicators(df, sma_n, fast_n, slow_n, look_n, pull_atr)

    uptrend_structure = close > ind["sma_trend"]
    shallow_pullback = (close < ind["sma_fast"]) & (close > ind["sma_slow"])
    depth_ok = ind["pullback_depth"] <= ind["pullback_limit"]

    valid = uptrend_structure & shallow_pullback & depth_ok & ind["sma_trend"].notna() & ind["atr14"].notna()

    entries = valid.fillna(False)

    breakout_exit = close > ind["rolling_high"].shift(1)
    exits = breakout_exit.fillna(False)

    entries = entries & ~entries.shift(1).fillna(False)

    return entries, exits