import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "sma_n": (30, 200, "int"),
    "atr_mult": (1.0, 4.0, "float"),
    "hold_bars": (2, 24, "int"),
}


def indicators(df, hora_entrada, sma_n, atr_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    bar_range = high - low

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["close_vs_sma"] = close - sma
    out["range_vs_atr_limit"] = bar_range - (atr * atr_mult)
    out["hour"] = df.index.hour
    return out


def generate_signals(df, hora_entrada, sma_n, atr_mult, hold_bars):
    ind = indicators(df, hora_entrada, sma_n, atr_mult, hold_bars)

    close = df["close"]
    hour = ind["hour"]

    sma_prev = ind["sma"].shift(1)
    close_prev = close.shift(1)
    range_prev = ind["bar_range"].shift(1)
    atr_prev = ind["atr"].shift(1)

    trend_ok = close_prev > sma_prev
    no_dislocation = range_prev <= (atr_prev * atr_mult)
    is_entry_hour = hour == hora_entrada

    entries = is_entry_hour & trend_ok & no_dislocation
    entries = entries.fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exit_mask = np.zeros(n, dtype=bool)
    exit_positions = entry_idx + hold_bars
    valid = exit_positions < n
    exit_mask[exit_positions[valid]] = True

    exits = pd.Series(exit_mask, index=df.index)

    return entries, exits