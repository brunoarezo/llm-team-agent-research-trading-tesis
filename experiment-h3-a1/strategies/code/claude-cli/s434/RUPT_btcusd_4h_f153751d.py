import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "channel_len": (10, 50, "int"),
    "comp_mult": (1.5, 7.0, "float"),
    "atr_len": (20, 100, "int"),
    "hold_bars": (5, 30, "int"),
    "stop_len": (5, 20, "int"),
}


def _atr(high, low, close, atr_len):
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()
    return atr


def indicators(df, channel_len, comp_mult, atr_len, hold_bars, stop_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Canal de los últimos channel_len cierres, SIN incluir la barra actual
    prev_close = close.shift(1)
    channel_high = prev_close.rolling(window=channel_len, min_periods=channel_len).max()
    channel_low = prev_close.rolling(window=channel_len, min_periods=channel_len).min()
    channel_range = channel_high - channel_low

    atr = _atr(high, low, close, atr_len)

    compression_ratio = channel_range / atr

    stop_level = prev_close.rolling(window=stop_len, min_periods=stop_len).min()

    out = pd.DataFrame(index=df.index)
    out["channel_high"] = channel_high
    out["channel_low"] = channel_low
    out["channel_range"] = channel_range
    out["atr"] = atr
    out["compression_ratio"] = compression_ratio
    out["stop_level"] = stop_level
    out["close"] = close
    return out


def generate_signals(df, channel_len, comp_mult, atr_len, hold_bars, stop_len):
    ind = indicators(df, channel_len, comp_mult, atr_len, hold_bars, stop_len)

    close = df["close"]

    breakout = close > ind["channel_high"]
    compressed = ind["compression_ratio"] < comp_mult

    entries = (breakout & compressed).fillna(False)

    # Salida por stop: cierre cae por debajo del mínimo de los últimos stop_len cierres
    stop_exit = (close < ind["stop_level"]).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    stop_arr = stop_exit.to_numpy()

    in_position = False
    bars_in_trade = 0
    exit_mask = np.zeros(n, dtype=bool)

    entry_set = set(entry_positions.tolist())

    for i in range(n):
        if not in_position:
            if i in entry_set:
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if stop_arr[i] or bars_in_trade >= hold_bars:
                exit_mask[i] = True
                in_position = False
                bars_in_trade = 0

    exits = pd.Series(exit_mask, index=df.index)

    return entries, exits