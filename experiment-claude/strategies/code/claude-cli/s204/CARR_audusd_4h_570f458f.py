import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (10, 60, "int"),
    "atr_n": (5, 30, "int"),
    "vol_lookback": (30, 150, "int"),
    "vol_pct": (0.3, 0.7, "float"),
}


def indicators(df, sma_n, atr_n, vol_lookback, vol_pct):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    norm_range = atr / close

    vol_threshold = norm_range.rolling(vol_lookback, min_periods=vol_lookback).quantile(vol_pct)

    rng = (high - low).replace(0, np.nan)
    close_position = (close - low) / rng

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["norm_range"] = norm_range
    out["vol_threshold"] = vol_threshold
    out["close_position"] = close_position
    return out


def generate_signals(df, sma_n, atr_n, vol_lookback, vol_pct):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, sma_n, atr_n, vol_lookback, vol_pct)
    sma = ind["sma"]
    norm_range = ind["norm_range"]
    vol_threshold = ind["vol_threshold"]
    close_position = ind["close_position"]

    above_sma = close > sma
    calm_regime = norm_range < vol_threshold
    bullish_bar = (close > open_) | (close_position > (2.0 / 3.0))

    valid = sma.notna() & norm_range.notna() & vol_threshold.notna() & close_position.notna()

    entries = above_sma & calm_regime & bullish_bar & valid
    entries = entries.fillna(False)

    vol_expansion = norm_range >= vol_threshold
    below_sma = close < sma

    exits = (vol_expansion | below_sma) & valid
    exits = exits.fillna(False)

    return entries, exits