import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "break_bars": (15, 650, "int"),
    "trend_len": (60, 1600, "int"),
    "hold_bars": (8, 220, "int"),
    "trail_mult": (1.0, 7.0, "float"),
    "atr_len": (15, 220, "int"),
}


def indicators(df, break_bars, trend_len, hold_bars, trail_mult, atr_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prior_max_close = close.shift(1).rolling(break_bars, min_periods=break_bars).max()
    sma_trend = close.rolling(trend_len, min_periods=trend_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    breakout = close > prior_max_close
    above_trend = close > sma_trend

    out = pd.DataFrame({
        "close": close,
        "prior_max_close": prior_max_close,
        "sma_trend": sma_trend,
        "atr": atr,
        "breakout": breakout.astype(float),
        "above_trend": above_trend.astype(float),
    }, index=df.index)
    return out


def generate_signals(df, break_bars, trend_len, hold_bars, trail_mult, atr_len):
    close = df["close"]
    n = len(df)

    ind = indicators(df, break_bars, trend_len, hold_bars, trail_mult, atr_len)
    prior_max_close = ind["prior_max_close"]
    sma_trend = ind["sma_trend"]
    atr = ind["atr"]

    raw_signal = (close > prior_max_close) & (close > sma_trend)
    raw_signal = raw_signal.fillna(False)

    valid = prior_max_close.notna() & sma_trend.notna() & atr.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0
    peak_close_since_entry = -np.inf

    close_vals = close.values
    sma_vals = sma_trend.values
    atr_vals = atr.values
    sig_vals = raw_signal.values
    valid_vals = valid.values

    for i in range(n):
        c = close_vals[i]

        if in_position:
            bars_since_entry += 1
            if c > peak_close_since_entry:
                peak_close_since_entry = c

            a = atr_vals[i]
            s = sma_vals[i]

            exit_time = bars_since_entry >= hold_bars
            exit_trail = (not math.isnan(a)) and (c < peak_close_since_entry - trail_mult * a)
            exit_trend = (not math.isnan(s)) and (c < s)

            if exit_time or exit_trail or exit_trend:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0
                peak_close_since_entry = -np.inf

        # Entry check (can re-trigger reset of hold counter even if already in position,
        # but per rules: "si ya hay posicion, no se duplica" -> only enter when flat)
        if valid_vals[i] and sig_vals[i] and not in_position:
            entries.iloc[i] = True
            in_position = True
            bars_since_entry = 0
            peak_close_since_entry = c

    return entries, exits