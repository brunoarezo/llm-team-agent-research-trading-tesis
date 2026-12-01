import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast": (5, 30, "int"),
    "slow": (40, 120, "int"),
    "vol_win": (10, 40, "int"),
    "trail": (5, 30, "int"),
}


def indicators(df, fast, slow, vol_win, trail):
    close = df["close"]

    sma_slow = close.rolling(slow).mean()
    sma_fast = close.rolling(fast).mean()

    roc_fast = close.pct_change(fast)

    returns = close.pct_change()
    rolling_vol = returns.rolling(vol_win).std()
    vol_median_250 = rolling_vol.rolling(250, min_periods=vol_win).median()

    trail_min = close.rolling(trail).min()

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["sma_fast"] = sma_fast
    out["roc_fast"] = roc_fast
    out["rolling_vol"] = rolling_vol
    out["vol_median_250"] = vol_median_250
    out["trail_min"] = trail_min
    return out


def generate_signals(df, fast, slow, vol_win, trail):
    ind = indicators(df, fast, slow, vol_win, trail)
    close = df["close"]

    above_slow = close > ind["sma_slow"]
    positive_momentum = ind["roc_fast"] > 0
    low_vol_regime = ind["rolling_vol"] < ind["vol_median_250"]

    entries = above_slow & positive_momentum & low_vol_regime
    entries = entries.fillna(False)

    below_fast = close < ind["sma_fast"]
    below_trail_min = close < ind["trail_min"].shift(1)

    exits = below_fast | below_trail_min
    exits = exits.fillna(False)

    return entries, exits