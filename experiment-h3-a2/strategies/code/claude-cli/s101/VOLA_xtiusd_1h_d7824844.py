import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "lookback": (60, 300, "int"),
    "pctl": (5.0, 35.0, "float"),
    "brk_n": (5, 40, "int"),
    "hold_max": (10, 120, "int"),
}


def indicators(df, atr_n, lookback, pctl, brk_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n).mean()
    rango_rel = atr / close

    # Umbrales de percentil calculados solo con barras pasadas y la actual
    # (ventana rolling, sin mirar hacia adelante).
    q_low = rango_rel.rolling(lookback).quantile(pctl / 100.0)
    q_high = rango_rel.rolling(lookback).quantile(0.80)

    # Máximo/mínimo de las últimas brk_n barras EXCLUYENDO la actual.
    roll_high = high.shift(1).rolling(brk_n).max()
    roll_low = low.shift(1).rolling(brk_n).min()

    out = pd.DataFrame(
        {
            "atr": atr,
            "rango_rel": rango_rel,
            "q_low": q_low,
            "q_high": q_high,
            "roll_high": roll_high,
            "roll_low": roll_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, lookback, pctl, brk_n, hold_max):
    ind = indicators(df, atr_n, lookback, pctl, brk_n, hold_max)

    rango_rel = ind["rango_rel"]
    close = df["close"]

    compression = rango_rel < ind["q_low"]
    compression_prev = compression.shift(1).fillna(False)  # compresión en la barra anterior

    expansion_consumed = (rango_rel > ind["q_high"]).fillna(False)

    breakout_up = (close > ind["roll_high"]).fillna(False)
    breakout_down = (close < ind["roll_low"]).fillna(False)

    entry_signal = (compression_prev & breakout_up).fillna(False)
    exit_signal_raw = (breakout_down | expansion_consumed).fillna(False)

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    entry_vals = entry_signal.to_numpy()
    exit_vals = exit_signal_raw.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_vals[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits