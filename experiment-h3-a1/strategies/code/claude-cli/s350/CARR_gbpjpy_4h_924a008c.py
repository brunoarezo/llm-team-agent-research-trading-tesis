import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (40, 160, "int"),
    "lookback": (10, 60, "int"),
    "pullback_pct": (0.3, 3.0, "float"),
    "hold_bars": (5, 40, "int"),
}


def indicators(df, trend_len, lookback, pullback_pct, hold_bars):
    close = df["close"]
    high = df["high"]

    sma = close.rolling(trend_len).mean()
    sma_shift = sma.shift(trend_len // 4)

    highest_high = high.rolling(lookback).max()

    pullback_upper = highest_high * (1 - pullback_pct / 100.0)
    pullback_lower = highest_high * (1 - 3 * pullback_pct / 100.0)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["sma_shift"] = sma_shift
    out["highest_high"] = highest_high
    out["pullback_upper"] = pullback_upper
    out["pullback_lower"] = pullback_lower
    out["prev_high"] = high.shift(1)
    return out


def generate_signals(df, trend_len, lookback, pullback_pct, hold_bars):
    close = df["close"]
    high = df["high"]

    sma = close.rolling(trend_len).mean()
    sma_shift = sma.shift(trend_len // 4)

    # Todo calculado hasta la barra anterior para evitar look-ahead.
    sma_prev = sma.shift(1)
    sma_shift_prev = sma_shift.shift(1)
    highest_high_prev = high.rolling(lookback).max().shift(1)
    prev_high = high.shift(1)

    carry_regime = (close > sma_prev) & (sma_prev > sma_shift_prev)

    pullback_upper = highest_high_prev * (1 - pullback_pct / 100.0)
    pullback_lower = highest_high_prev * (1 - 3 * pullback_pct / 100.0)
    shallow_pullback = (close <= pullback_upper) & (close > pullback_lower)

    not_breakout_close = close < prev_high

    entries = (carry_regime & shallow_pullback & not_breakout_close).fillna(False)

    recovered = (close >= highest_high_prev).fillna(False)
    regime_broken = (close < sma_prev).fillna(False)

    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entries_arr = entries.to_numpy()
    recovered_arr = recovered.to_numpy()
    regime_broken_arr = regime_broken.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_held = i - entry_idx
            if recovered_arr[i] or regime_broken_arr[i] or bars_held >= hold_bars:
                exits_arr[i] = True
                in_position = False
        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits