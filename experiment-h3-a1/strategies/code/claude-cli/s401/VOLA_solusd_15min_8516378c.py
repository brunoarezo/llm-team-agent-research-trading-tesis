import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "range_window": (10, 70, "int"),
    "brk_atr": (0.2, 1.2, "float"),
    "vol_mult": (1.0, 4.0, "float"),
    "trail_atr": (1.0, 4.0, "float"),
    "hold_bars": (4, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, range_window, brk_atr, vol_mult, trail_atr, hold_bars):
    tr = _true_range(df)
    atr = tr.rolling(range_window, min_periods=range_window).mean()

    # Máximo de las últimas range_window barras EXCLUYENDO la barra actual
    prior_high = df["high"].shift(1).rolling(range_window, min_periods=range_window).max()

    # Volumen medio de las últimas range_window barras EXCLUYENDO la actual
    avg_volume = df["volume"].shift(1).rolling(range_window, min_periods=range_window).mean()

    breakout_level = prior_high + brk_atr * atr
    breakout_margin = df["close"] - breakout_level
    volume_ratio = df["volume"] / avg_volume

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["prior_high"] = prior_high
    out["avg_volume"] = avg_volume
    out["breakout_level"] = breakout_level
    out["breakout_margin"] = breakout_margin
    out["volume_ratio"] = volume_ratio
    return out


def generate_signals(df, range_window, brk_atr, vol_mult, trail_atr, hold_bars):
    ind = indicators(df, range_window, brk_atr, vol_mult, trail_atr, hold_bars)

    breakout_cond = ind["breakout_margin"] > 0
    volume_cond = ind["volume_ratio"] > vol_mult
    raw_entry = breakout_cond & volume_cond & ind["atr"].notna() & ind["avg_volume"].notna()

    # Entrada en la apertura de la barra siguiente a la señal
    entries = raw_entry.shift(1, fill_value=False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    highest_since_entry = -np.inf
    atr_values = ind["atr"].values
    close_values = df["close"].values
    high_values = df["high"].values
    entries_values = entries.values

    for i in range(n):
        if in_position:
            if high_values[i] > highest_since_entry:
                highest_since_entry = high_values[i]

            current_atr = atr_values[i]
            trail_stop = highest_since_entry - trail_atr * current_atr if not math.isnan(current_atr) else np.nan

            bars_held = i - entry_idx
            exit_signal = False
            if not math.isnan(trail_stop) and close_values[i] < trail_stop:
                exit_signal = True
            if bars_held >= hold_bars:
                exit_signal = True

            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                highest_since_entry = -np.inf
                continue

        if (not in_position) and entries_values[i]:
            in_position = True
            entry_idx = i
            highest_since_entry = high_values[i]

    return entries, exits