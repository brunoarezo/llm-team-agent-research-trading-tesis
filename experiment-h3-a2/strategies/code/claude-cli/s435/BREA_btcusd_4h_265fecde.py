import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 50, "int"),
    "atr_len": (10, 40, "int"),
    "buffer_atr": (0.2, 1.2, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, lookback, atr_len, buffer_atr, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()

    # Máximo de las `lookback` barras PREVIAS (excluye la barra actual).
    prior_high = high.shift(1).rolling(window=lookback, min_periods=lookback).max()

    breakout_level = prior_high + buffer_atr * atr
    excess = close - breakout_level

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["prior_high"] = prior_high
    out["breakout_level"] = breakout_level
    out["excess"] = excess
    return out


def generate_signals(df, lookback, atr_len, buffer_atr, hold_bars):
    ind = indicators(df, lookback, atr_len, buffer_atr, hold_bars)

    raw_entry = ind["excess"] > 0
    valid = ind["breakout_level"].notna()
    entry_signal = raw_entry & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    entry_idx = df.index.get_indexer(df.index)  # posiciones enteras

    for i in range(len(df)):
        if in_position:
            bars_since_entry += 1
            if bars_since_entry >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0
            continue

        if entry_signal.iloc[i]:
            entries.iloc[i] = True
            in_position = True
            bars_since_entry = 0

    return entries, exits