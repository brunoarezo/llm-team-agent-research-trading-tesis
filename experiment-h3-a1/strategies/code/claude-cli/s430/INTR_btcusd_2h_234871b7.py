import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_bars": (1, 8, "int"),
    "drop_atr": (0.1, 1.5, "float"),
    "hold_bars": (1, 8, "int"),
    "atr_len": (10, 120, "int"),
}


def indicators(df, lookback_bars, drop_atr, hold_bars, atr_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    hour = pd.Series(df.index.hour, index=df.index)
    is_stamp = hour.isin([0, 8, 16])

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
    atr_ref = atr.shift(1)

    # Ventana de presión previa al sello: termina en la barra justo antes del sello
    close_before_window = close.shift(1 + lookback_bars)
    close_end_window = close.shift(1)

    pre_ret = close_end_window / close_before_window - 1
    price_drop = close_before_window - close_end_window
    drop_threshold = drop_atr * atr_ref

    cond_a = is_stamp & (pre_ret < 0) & (price_drop > drop_threshold)
    cond_b = close > low

    out = pd.DataFrame(
        {
            "is_stamp": is_stamp.astype(float),
            "pre_ret": pre_ret,
            "atr": atr,
            "price_drop": price_drop,
            "drop_threshold": drop_threshold,
            "close_before_window": close_before_window,
            "cond_a": cond_a.astype(float),
            "cond_b": cond_b.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback_bars, drop_atr, hold_bars, atr_len):
    ind = indicators(df, lookback_bars, drop_atr, hold_bars, atr_len)

    cond_a = ind["cond_a"] > 0.5
    cond_b = ind["cond_b"] > 0.5
    raw_entry = (cond_a & cond_b).fillna(False)

    close_vals = df["close"].to_numpy()
    target_vals = ind["close_before_window"].to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    target_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            reverted = (not np.isnan(target_level)) and (close_vals[i] >= target_level)
            if bars_held >= hold_bars or reverted:
                exits.iloc[i] = True
                in_position = False

        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                target_level = target_vals[i]

    return entries, exits