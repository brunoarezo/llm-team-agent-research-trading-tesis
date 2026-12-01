import pandas as pd
import numpy as np

PARAM_SPACE = {
    "breakout_len": (10, 160, "int"),
    "exit_len": (6, 60, "int"),
    "trend_len": (60, 500, "int"),
    "atr_mult": (1.0, 5.0, "float"),
}


def _atr(df, n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, breakout_len, exit_len, trend_len, atr_mult):
    close = df["close"]

    breakout_high = close.shift(1).rolling(breakout_len, min_periods=breakout_len).max()
    exit_low = close.shift(1).rolling(exit_len, min_periods=exit_len).min()
    trend_sma = close.rolling(trend_len, min_periods=trend_len).mean()
    atr48 = _atr(df, 48)

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["breakout_high"] = breakout_high
    out["exit_low"] = exit_low
    out["trend_sma"] = trend_sma
    out["atr48"] = atr48
    out["atr_mult"] = atr_mult
    return out


def generate_signals(df, breakout_len, exit_len, trend_len, atr_mult):
    close = df["close"]

    breakout_high = close.shift(1).rolling(breakout_len, min_periods=breakout_len).max()
    exit_low = close.shift(1).rolling(exit_len, min_periods=exit_len).min()
    trend_sma = close.rolling(trend_len, min_periods=trend_len).mean()
    atr48 = _atr(df, 48)

    raw_entry = (close > breakout_high) & (close > trend_sma)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    peak_close = -np.inf

    close_vals = close.values
    exit_low_vals = exit_low.values
    atr_vals = atr48.values
    raw_entry_vals = raw_entry.values

    valid_vals = (~np.isnan(exit_low_vals)) & (~np.isnan(atr_vals))

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                peak_close = close_vals[i]
        else:
            peak_close = max(peak_close, close_vals[i])
            exit_signal = False

            if valid_vals[i]:
                stop_level = peak_close - atr_mult * atr_vals[i]
                if close_vals[i] < exit_low_vals[i] or close_vals[i] <= stop_level:
                    exit_signal = True

            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                peak_close = -np.inf

    return entries, exits