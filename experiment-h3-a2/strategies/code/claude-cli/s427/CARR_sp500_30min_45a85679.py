import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "rv_lookback": (10, 60, "int"),
    "rv_quantile": (0.2, 0.6, "float"),
    "exit_rv_quantile": (0.6, 0.95, "float"),
    "rv_rank_window": (300, 2500, "int"),
    "trend_ma": (50, 450, "int"),
}


def indicators(df, rv_lookback, rv_quantile, exit_rv_quantile, rv_rank_window, trend_ma):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    realized_var = log_ret.pow(2).rolling(window=rv_lookback, min_periods=rv_lookback).sum()

    min_periods_rank = max(2, rv_rank_window // 5)
    entry_rank = realized_var.rolling(window=rv_rank_window, min_periods=min_periods_rank).quantile(rv_quantile)
    exit_rank = realized_var.rolling(window=rv_rank_window, min_periods=min_periods_rank).quantile(exit_rv_quantile)

    sma_trend = close.rolling(window=trend_ma, min_periods=trend_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["realized_var"] = realized_var
    out["entry_rank_threshold"] = entry_rank
    out["exit_rank_threshold"] = exit_rank
    out["sma_trend"] = sma_trend
    out["close"] = close

    return out


def generate_signals(df, rv_lookback, rv_quantile, exit_rv_quantile, rv_rank_window, trend_ma):
    ind = indicators(df, rv_lookback, rv_quantile, exit_rv_quantile, rv_rank_window, trend_ma)

    close = ind["close"]
    realized_var = ind["realized_var"]
    entry_rank_threshold = ind["entry_rank_threshold"]
    exit_rank_threshold = ind["exit_rank_threshold"]
    sma_trend = ind["sma_trend"]

    valid = realized_var.notna() & entry_rank_threshold.notna() & exit_rank_threshold.notna() & sma_trend.notna()

    low_vol = realized_var < entry_rank_threshold
    above_trend = close > sma_trend
    entry_condition = valid & low_vol & above_trend

    high_vol = realized_var > exit_rank_threshold
    below_trend = close < sma_trend
    exit_condition = valid & (high_vol | below_trend)

    entries_raw = entry_condition.shift(1).fillna(False)
    exits_raw = exit_condition.shift(1).fillna(False)

    entries = entries_raw & ~exits_raw
    exits = exits_raw

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits