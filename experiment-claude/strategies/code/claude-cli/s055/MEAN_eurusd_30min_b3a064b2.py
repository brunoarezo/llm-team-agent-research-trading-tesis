import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (10, 30, "int"),
    "range_lookback": (3, 10, "int"),
    "range_percentile_window": (30, 90, "int"),
    "k_atr": (0.5, 2.0, "float"),
    "vol_mult": (1.0, 2.5, "float"),
}


def indicators(df, atr_period, range_lookback, range_percentile_window, k_atr, vol_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    bar_range = high - low
    rolling_range = bar_range.rolling(range_lookback, min_periods=range_lookback).mean()

    range_quantile = rolling_range.rolling(
        range_percentile_window, min_periods=range_percentile_window
    ).quantile(0.25)

    vol_ma = volume.rolling(atr_period, min_periods=atr_period).mean()

    ma20 = close.rolling(20, min_periods=20).mean()

    drop_threshold = prev_close - k_atr * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rolling_range"] = rolling_range
    out["range_quantile25"] = range_quantile
    out["vol_ma"] = vol_ma
    out["ma20"] = ma20
    out["drop_threshold"] = drop_threshold
    return out


def generate_signals(df, atr_period, range_lookback, range_percentile_window, k_atr, vol_mult):
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, atr_period, range_lookback, range_percentile_window, k_atr, vol_mult)

    narrow_regime = ind["rolling_range"] <= ind["range_quantile25"]
    sharp_drop = close <= ind["drop_threshold"]
    vol_spike = volume >= vol_mult * ind["vol_ma"]

    entries = narrow_regime & sharp_drop & vol_spike
    entries = entries.fillna(False)

    above_ma = close > ind["ma20"]
    exits = above_ma.fillna(False)

    valid = ind["atr"].notna() & ind["rolling_range"].notna() & ind["range_quantile25"].notna() & ind["vol_ma"].notna()
    entries = entries & valid

    return entries, exits