import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_atr": (5, 40, "int"),
    "comp_bars": (3, 20, "int"),
    "comp_pct": (0.05, 0.5, "float"),
    "k_break": (0.1, 2.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_atr, comp_bars, comp_pct, k_break, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    atr_prev = atr.shift(1)

    roll_high_prev = high.rolling(window=n_atr, min_periods=n_atr).max().shift(1)
    roll_low_prev = low.rolling(window=n_atr, min_periods=n_atr).min().shift(1)

    atr_quantile = atr.rolling(window=100, min_periods=100).quantile(comp_pct)
    compressed = (atr < atr_quantile).astype(float)
    compressed_run_prev = (
        compressed.rolling(window=comp_bars, min_periods=comp_bars).sum().shift(1)
    )

    breakout_level = roll_high_prev + k_break * atr_prev
    breakout_distance = close - breakout_level

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["roll_high_prev"] = roll_high_prev
    out["roll_low_prev"] = roll_low_prev
    out["atr_quantile"] = atr_quantile
    out["compressed"] = compressed
    out["compressed_run_prev"] = compressed_run_prev
    out["breakout_level"] = breakout_level
    out["breakout_distance"] = breakout_distance
    return out


def generate_signals(df, n_atr, comp_bars, comp_pct, k_break, hold_max):
    ind = indicators(df, n_atr, comp_bars, comp_pct, k_break, hold_max)
    close = df["close"]

    compression_ok = ind["compressed_run_prev"] >= comp_bars
    breakout_raw = close > ind["breakout_level"]
    entry_signal = (breakout_raw & compression_ok).fillna(False).to_numpy()

    stop_level = ind["roll_low_prev"].to_numpy()
    valid_stop = ~ind["roll_low_prev"].isna().to_numpy()
    close_arr = close.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_signal[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            stop_hit = valid_stop[i] and (close_arr[i] < stop_level[i])
            time_hit = bars_held >= hold_max
            if stop_hit or time_hit:
                exits[i] = True
                in_position = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s