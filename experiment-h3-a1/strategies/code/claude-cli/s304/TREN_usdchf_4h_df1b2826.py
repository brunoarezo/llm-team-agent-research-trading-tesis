import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_rapida": (10, 40, "int"),
    "sma_lenta": (40, 120, "int"),
    "vol_n": (10, 40, "int"),
    "vol_median_n": (150, 350, "int"),
}


def indicators(df, sma_rapida, sma_lenta, vol_n, vol_median_n):
    close = df["close"]

    sma_fast = close.rolling(sma_rapida).mean()
    sma_slow = close.rolling(sma_lenta).mean()

    returns = close.pct_change()
    realized_vol = returns.rolling(vol_n).std()
    vol_median = realized_vol.rolling(vol_median_n).median()

    lowest_low_fast = df["low"].rolling(sma_rapida).min()

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["lowest_low_fast"] = lowest_low_fast
    out["low_vol_regime"] = (realized_vol < vol_median).astype(float)

    return out


def generate_signals(df, sma_rapida, sma_lenta, vol_n, vol_median_n):
    ind = indicators(df, sma_rapida, sma_lenta, vol_n, vol_median_n)
    close = df["close"]

    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]
    low_vol_regime = ind["realized_vol"] < ind["vol_median"]

    trend_up = (close > sma_fast) & (sma_fast > sma_slow)

    entries = trend_up & low_vol_regime
    entries = entries.fillna(False)

    sma_cross_down = (sma_fast < sma_slow) & (sma_fast.shift(1) >= sma_slow.shift(1))
    breakdown = close < ind["lowest_low_fast"]

    exits = (sma_cross_down | breakdown).fillna(False)

    return entries, exits