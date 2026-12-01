import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_larga": (100, 300, "int"),
    "atr_n": (7, 21, "int"),
    "contrac_mult": (0.6, 0.95, "float"),
    "hold_max": (10, 40, "int"),
    "breakout_lookback": (5, 20, "int"),
}


def indicators(df, sma_larga, atr_n, contrac_mult, hold_max, breakout_lookback):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_long = close.rolling(sma_larga, min_periods=sma_larga).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_avg100 = atr.rolling(100, min_periods=100).mean()

    close_lag3 = close.shift(3)

    recent_high_prev = high.shift(1).rolling(breakout_lookback, min_periods=breakout_lookback).max()

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma_long
    out["atr"] = atr
    out["atr_avg100"] = atr_avg100
    out["atr_ratio"] = atr / atr_avg100
    out["close_lag3"] = close_lag3
    out["recent_high_prev"] = recent_high_prev
    return out


def generate_signals(df, sma_larga, atr_n, contrac_mult, hold_max, breakout_lookback):
    close = df["close"]
    ind = indicators(df, sma_larga, atr_n, contrac_mult, hold_max, breakout_lookback)

    regime_up = close > ind["sma_long"]
    contraction = ind["atr"] < (contrac_mult * ind["atr_avg100"])
    pause = close < ind["close_lag3"]

    entry_cond = regime_up & contraction & pause
    entry_cond = entry_cond.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    entry_ref_high = np.nan

    close_vals = close.values
    sma_vals = ind["sma_long"].values
    recent_high_vals = ind["recent_high_prev"].values
    entry_vals = entry_cond.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            exit_now = False

            if not np.isnan(entry_ref_high) and close_vals[i] > entry_ref_high:
                exit_now = True
            elif not np.isnan(sma_vals[i]) and close_vals[i] < sma_vals[i]:
                exit_now = True
            elif bars_in_trade >= hold_max:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                entry_ref_high = np.nan
        else:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                entry_ref_high = recent_high_vals[i]

    return entries, exits