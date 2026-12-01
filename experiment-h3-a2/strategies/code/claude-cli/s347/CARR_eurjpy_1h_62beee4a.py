import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_slow": (100, 300, "int"),
    "pullback_bars": (5, 30, "int"),
    "atr_len": (7, 30, "int"),
    "pullback_atr": (0.5, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_slow, pullback_bars, atr_len, pullback_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_slow = close.rolling(ma_slow, min_periods=ma_slow).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    rolling_low = low.rolling(pullback_bars, min_periods=pullback_bars).min()
    rolling_high = high.rolling(pullback_bars, min_periods=pullback_bars).max()

    drawdown = (close - rolling_low) / atr

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["atr"] = atr
    out["rolling_low"] = rolling_low
    out["rolling_high"] = rolling_high
    out["drawdown_atr"] = drawdown
    out["carry_on"] = close > sma_slow
    return out


def generate_signals(df, ma_slow, pullback_bars, atr_len, pullback_atr, hold_max):
    close = df["close"]
    ind = indicators(df, ma_slow, pullback_bars, atr_len, pullback_atr, hold_max)

    carry_on = ind["carry_on"].shift(1)
    drawdown = ind["drawdown_atr"].shift(1)
    rolling_high_prev = ind["rolling_high"].shift(1)
    sma_slow_prev = ind["sma_slow"].shift(1)

    valid = drawdown.notna() & rolling_high_prev.notna() & sma_slow_prev.notna()

    entries = valid & carry_on.fillna(False) & (drawdown < pullback_atr)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    target_level = np.nan

    close_vals = close.values
    sma_prev_vals = sma_slow_prev.values
    rh_prev_vals = rolling_high_prev.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            recovered = close_vals[i] > target_level
            lost_carry = (
                not np.isnan(sma_prev_vals[i]) and close_vals[i] < sma_prev_vals[i]
            )
            timed_out = bars_held >= hold_max
            if recovered or lost_carry or timed_out:
                exits.iloc[i] = True
                in_position = False
        else:
            if entries_vals[i]:
                in_position = True
                entry_idx = i
                target_level = rh_prev_vals[i]

    return entries, exits