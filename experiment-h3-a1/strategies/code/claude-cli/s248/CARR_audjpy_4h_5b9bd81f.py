import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (60, 240, "int"),
    "n_lookback": (10, 60, "int"),
    "atr_n": (7, 30, "int"),
    "hold_max": (5, 40, "int"),
    "slope_mult": (2, 8, "int"),
}


def indicators(df, n_largo, n_lookback, atr_n, hold_max, slope_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_largo = close.rolling(n_largo, min_periods=n_largo).mean()

    slope_period = max(2, n_largo // slope_mult)
    sma_slope = sma_largo - sma_largo.shift(slope_period)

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

    rolling_high_excl = high.shift(1).rolling(n_lookback, min_periods=n_lookback).max()

    pullback_atr = (rolling_high_excl - close) / atr

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_slope"] = sma_slope
    out["atr"] = atr
    out["rolling_high_excl"] = rolling_high_excl
    out["pullback_atr"] = pullback_atr
    return out


def generate_signals(df, n_largo, n_lookback, atr_n, hold_max, slope_mult):
    close = df["close"]
    ind = indicators(df, n_largo, n_lookback, atr_n, hold_max, slope_mult)

    uptrend_price = close > ind["sma_largo"]
    uptrend_slope = ind["sma_slope"] > 0
    shallow_pullback = (ind["pullback_atr"] >= 0.5) & (ind["pullback_atr"] <= 2.0)
    resuming = close > close.shift(1)

    valid = ind["sma_largo"].notna() & ind["sma_slope"].notna() & ind["atr"].notna() & ind["rolling_high_excl"].notna()

    entries = uptrend_price & uptrend_slope & shallow_pullback & resuming & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_high_ref = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            cond_breakout = close.iloc[i] > entry_high_ref
            cond_time = bars_held >= hold_max
            cond_structure = close.iloc[i] < ind["sma_largo"].iloc[i] if not np.isnan(ind["sma_largo"].iloc[i]) else False

            if cond_breakout or cond_time or cond_structure:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_high_ref = np.nan
                if entries.iloc[i]:
                    in_position = True
                    entry_idx = i
                    entry_high_ref = ind["rolling_high_excl"].iloc[i]
                continue
        else:
            if entries.iloc[i]:
                in_position = True
                entry_idx = i
                entry_high_ref = ind["rolling_high_excl"].iloc[i]
            else:
                entries.iloc[i] = False

        if in_position and entry_idx == i:
            pass

    entries = entries & (~exits | False)
    return entries, exits