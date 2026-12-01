import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "expansion_mult": (1.2, 3.2, "float"),
    "espera_bars": (1, 10, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, atr_n, expansion_mult, espera_bars, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = true_range.rolling(window=atr_n, min_periods=atr_n).mean()
    range_norm = true_range / atr

    bearish_expansion = (range_norm > expansion_mult) & (close < open_)
    expansion_flag = bearish_expansion.astype(float)

    low_exp = low.shift(espera_bars)
    range_exp = true_range.shift(espera_bars)
    threshold_level = low_exp + 0.30 * range_exp

    sma_close = close.rolling(window=atr_n, min_periods=atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["range_norm"] = range_norm
    out["expansion_flag"] = expansion_flag
    out["low_exp"] = low_exp
    out["range_exp"] = range_exp
    out["threshold_level"] = threshold_level
    out["sma_close"] = sma_close
    return out


def generate_signals(df, atr_n, expansion_mult, espera_bars, hold_max):
    ind = indicators(df, atr_n, expansion_mult, espera_bars, hold_max)
    close = df["close"]

    bearish_expansion = ind["expansion_flag"] > 0.5
    expansion_lag = bearish_expansion.shift(espera_bars).fillna(False)

    still_depressed = close < ind["threshold_level"]
    stabilizing = close > close.shift(1)

    entries = (expansion_lag & still_depressed & stabilizing).fillna(False)
    entries = entries.astype(bool)

    exit_sma = (close > ind["sma_close"]).fillna(False)
    exit_time = entries.shift(hold_max).fillna(False)

    exits = (exit_sma | exit_time).astype(bool)

    return entries, exits