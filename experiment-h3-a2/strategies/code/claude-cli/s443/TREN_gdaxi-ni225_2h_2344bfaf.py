import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ratio_lookback": (15, 150, "int"),
    "confirm_bars": (1, 6, "int"),
    "exit_lookback": (3, 30, "int"),
}


def indicators(df_a, df_b, ratio_lookback, confirm_bars, exit_lookback):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    norm_a = close_a / close_a.iloc[0]
    norm_b = close_b / close_b.iloc[0]

    ratio = norm_a / norm_b
    ratio_ma = ratio.rolling(ratio_lookback, min_periods=ratio_lookback).mean()
    ma_slope = ratio_ma.diff()

    slope_positive = (ma_slope > 0).astype(int)
    confirm_up = slope_positive.rolling(confirm_bars, min_periods=confirm_bars).sum() == confirm_bars

    slope_negative = (ma_slope < 0).astype(int)
    confirm_down = slope_negative.rolling(confirm_bars, min_periods=confirm_bars).sum() == confirm_bars

    prior_max = ratio.shift(1).rolling(confirm_bars, min_periods=confirm_bars).max()
    prior_min = ratio.shift(1).rolling(confirm_bars, min_periods=confirm_bars).min()

    exit_channel_min = ratio.shift(1).rolling(exit_lookback, min_periods=exit_lookback).min()
    exit_channel_max = ratio.shift(1).rolling(exit_lookback, min_periods=exit_lookback).max()

    out = pd.DataFrame(index=common_idx)
    out["ratio"] = ratio
    out["ratio_ma"] = ratio_ma
    out["ma_slope"] = ma_slope
    out["confirm_up"] = confirm_up
    out["confirm_down"] = confirm_down
    out["prior_max"] = prior_max
    out["prior_min"] = prior_min
    out["exit_channel_min"] = exit_channel_min
    out["exit_channel_max"] = exit_channel_max
    return out


def generate_signals(df_a, df_b, ratio_lookback, confirm_bars, exit_lookback):
    ind = indicators(df_a, df_b, ratio_lookback, confirm_bars, exit_lookback)

    ratio = ind["ratio"]
    ratio_ma = ind["ratio_ma"]

    cheap_long = (ratio > ratio_ma) & ind["confirm_up"] & (ratio > ind["prior_max"])
    cheap_short = (ratio < ratio_ma) & ind["confirm_down"] & (ratio < ind["prior_min"])

    valid = ratio_ma.notna() & ind["exit_channel_min"].notna() & ind["exit_channel_max"].notna()

    entries_long = cheap_long & valid & (~cheap_short)
    entries_short = cheap_short & valid & (~cheap_long)

    exit_long_channel = ratio < ind["exit_channel_min"]
    exit_long_ma = ratio < ratio_ma
    exits_long = (exit_long_channel | exit_long_ma) & valid

    exit_short_channel = ratio > ind["exit_channel_max"]
    exit_short_ma = ratio > ratio_ma
    exits_short = (exit_short_channel | exit_short_ma) & valid

    entries_long = entries_long.fillna(False)
    exits_long = exits_long.fillna(False)
    entries_short = entries_short.fillna(False)
    exits_short = exits_short.fillna(False)

    return entries_long, exits_long, entries_short, exits_short