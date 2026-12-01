import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (20, 120, "int"),
    "pullback_atr": (0.5, 3.0, "float"),
    "atr_len": (7, 28, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, trend_len, pullback_atr, atr_len, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    sma_trend = close.rolling(trend_len, min_periods=trend_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    lookback = max(int(trend_len / 4), 1)
    # máximo de las últimas `lookback` barras PREVIAS a la actual (excluye la barra en curso)
    rolling_high_prev = high.shift(1).rolling(lookback, min_periods=lookback).max()

    pullback_distance = rolling_high_prev - close
    pullback_threshold = pullback_atr * atr

    bullish_structure = close > sma_trend
    pullback_condition = pullback_distance >= pullback_threshold
    absorption = close > open_

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "atr": atr,
            "rolling_high_prev": rolling_high_prev,
            "pullback_distance": pullback_distance,
            "pullback_threshold": pullback_threshold,
            "bullish_structure": bullish_structure.astype(float),
            "pullback_condition": pullback_condition.astype(float),
            "absorption": absorption.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_len, pullback_atr, atr_len, hold_max):
    ind = indicators(df, trend_len, pullback_atr, atr_len, hold_max)
    close = df["close"]

    sma_trend = ind["sma_trend"]
    rolling_high_prev = ind["rolling_high_prev"]

    entries_raw = (
        (ind["bullish_structure"] > 0)
        & (ind["pullback_condition"] > 0)
        & (ind["absorption"] > 0)
        & sma_trend.notna()
        & rolling_high_prev.notna()
        & ind["atr"].notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0
    target_level = np.nan
    invalidation_level = np.nan

    close_vals = close.values
    sma_vals = sma_trend.values
    high_prev_vals = rolling_high_prev.values
    entries_raw_vals = entries_raw.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_position += 1
            exit_target = (not np.isnan(target_level)) and (close_vals[i] > target_level)
            exit_invalid = (not np.isnan(sma_vals[i])) and (close_vals[i] < sma_vals[i])
            exit_time = bars_in_position >= hold_max

            if exit_target or exit_invalid or exit_time:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
                target_level = np.nan
                invalidation_level = np.nan
        else:
            if entries_raw_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0
                target_level = high_prev_vals[i]
                invalidation_level = sma_vals[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits