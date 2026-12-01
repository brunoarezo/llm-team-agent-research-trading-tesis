import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (80, 300, "int"),
    "ma_corto": (10, 40, "int"),
    "slope_lookback": (10, 40, "int"),
    "hold_max": (5, 40, "int"),
    "pullback_bars": (2, 6, "int"),
}


def indicators(df, ma_largo, ma_corto, slope_lookback, hold_max, pullback_bars):
    close = df["close"]

    sma_largo = close.rolling(ma_largo).mean()
    sma_corto = close.rolling(ma_corto).mean()
    sma_largo_prev = sma_largo.shift(slope_lookback)

    regime_up = (sma_largo > sma_largo_prev) & (close > sma_largo)

    below_corto = close < sma_corto
    above_largo = close > sma_largo

    rolling_low_prev = df["low"].shift(1).rolling(pullback_bars).min()
    pullback_confirmed = close < rolling_low_prev

    entry_raw = regime_up & below_corto & above_largo & pullback_confirmed

    stop_hit = close < sma_largo
    exit_raw = (close > sma_corto) | stop_hit

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_corto"] = sma_corto
    out["sma_largo_prev"] = sma_largo_prev
    out["regime_up"] = regime_up
    out["rolling_low_prev"] = rolling_low_prev
    out["pullback_confirmed"] = pullback_confirmed
    out["entry_raw"] = entry_raw
    out["exit_raw"] = exit_raw
    out["stop_hit"] = stop_hit

    return out


def generate_signals(df, ma_largo, ma_corto, slope_lookback, hold_max, pullback_bars):
    ind = indicators(df, ma_largo, ma_corto, slope_lookback, hold_max, pullback_bars)

    entry_raw = ind["entry_raw"].fillna(False)
    exit_raw = ind["exit_raw"].fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    entry_raw_vals = entry_raw.values
    exit_raw_vals = exit_raw.values

    for i in range(n):
        if not in_position:
            if entry_raw_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exit_raw_vals[i] or bars_in_trade >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits