import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_ma": (50, 150, "int"),
    "structure_lookback": (10, 40, "int"),
    "pull_ma": (10, 40, "int"),
    "pull_z": (0.5, 2.5, "float"),
    "exit_z": (0.0, 1.5, "float"),
}

HOLD_MAX = 20


def indicators(df, trend_ma, structure_lookback, pull_ma, pull_z, exit_z):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_ma).mean()
    sma_pull = close.rolling(pull_ma).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()

    min_recent = low.rolling(structure_lookback).min()
    min_prior = low.shift(structure_lookback).rolling(structure_lookback).min()

    displacement = (close - sma_pull) / atr14

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_pull"] = sma_pull
    out["atr14"] = atr14
    out["min_recent"] = min_recent
    out["min_prior"] = min_prior
    out["displacement_z"] = displacement
    out["uptrend_intact"] = (close > sma_trend) & (min_recent > min_prior)
    out["pullback_trigger"] = displacement < -pull_z
    out["exit_trigger"] = displacement > exit_z
    out["trend_broken"] = close < sma_trend

    return out


def generate_signals(df, trend_ma, structure_lookback, pull_ma, pull_z, exit_z):
    ind = indicators(df, trend_ma, structure_lookback, pull_ma, pull_z, exit_z)

    entries = (ind["uptrend_intact"] & ind["pullback_trigger"]).fillna(False)

    exit_signal = (ind["exit_trigger"] | ind["trend_broken"]).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_arr = exit_signal.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_arr[i] or bars_held >= HOLD_MAX:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits