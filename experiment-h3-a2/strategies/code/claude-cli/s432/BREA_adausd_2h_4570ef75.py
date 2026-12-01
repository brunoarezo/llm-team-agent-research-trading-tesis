import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "donchian_len": (10, 80, "int"),
    "squeeze_len": (5, 40, "int"),
    "squeeze_q": (0.1, 0.5, "float"),
    "hold_bars": (3, 30, "int"),
    "exit_len": (3, 20, "int"),
}


def indicators(df, donchian_len, squeeze_len, squeeze_q, hold_bars, exit_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Donchian upper channel (excluding current bar)
    donchian_high = high.rolling(donchian_len).max().shift(1)
    donchian_low_exit = low.rolling(exit_len).min().shift(1)

    # ATR largo (proxy de volatilidad de referencia)
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr_long_len = max(donchian_len * 2, 50)
    atr_long = tr.rolling(atr_long_len).mean()

    # Anchura del rango reciente (compresión)
    range_width = (high.rolling(squeeze_len).max() - low.rolling(squeeze_len).min())
    width_ratio = range_width / atr_long.replace(0, np.nan)

    # Cuantil rolling (expansivo hasta 500 valores) de width_ratio, sin mirar al futuro
    squeeze_threshold = width_ratio.rolling(500, min_periods=squeeze_len * 2).quantile(squeeze_q)

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["atr_long"] = atr_long
    out["width_ratio"] = width_ratio
    out["squeeze_threshold"] = squeeze_threshold
    out["is_squeeze"] = width_ratio < squeeze_threshold
    return out


def generate_signals(df, donchian_len, squeeze_len, squeeze_q, hold_bars, exit_len):
    close = df["close"]
    ind = indicators(df, donchian_len, squeeze_len, squeeze_q, hold_bars, exit_len)

    breakout = close > ind["donchian_high"]
    was_squeezed = ind["is_squeeze"].shift(1).fillna(False).astype(bool)

    raw_entry = (breakout & was_squeezed).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    exit_low_vals = ind["donchian_low_exit"].values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            revert = (not np.isnan(exit_low_vals[i])) and (close_vals[i] < exit_low_vals[i])
            time_exit = bars_held >= hold_bars
            if revert or time_exit:
                exits[i] = True
                in_position = False
                entry_idx = -1
            continue

        if raw_entry_vals[i]:
            entries[i] = True
            in_position = True
            entry_idx = i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits