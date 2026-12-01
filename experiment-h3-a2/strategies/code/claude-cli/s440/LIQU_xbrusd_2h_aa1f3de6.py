import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (8, 40, "int"),
    "rango_mult": (1.2, 3.5, "float"),
    "wick_ratio": (0.5, 0.9, "float"),
    "vol_mult": (1.0, 2.5, "float"),
    "atr_window": (10, 50, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, lookback, rango_mult, wick_ratio, vol_mult, atr_window):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    bar_range = high - low

    tr = _true_range(df)
    # ATR hasta la barra anterior: se calcula sobre tr y se desplaza 1 para
    # no usar el rango de la barra actual en su propio umbral.
    atr = tr.rolling(window=atr_window, min_periods=atr_window).mean().shift(1)

    range_vs_atr = bar_range / atr

    close_pos_in_range = (close - low) / bar_range.replace(0, np.nan)

    # mínimo de las lookback barras ANTERIORES (sin incluir la actual),
    # comparado contra el low actual.
    rolling_min_low_prev = low.shift(1).rolling(window=lookback, min_periods=lookback).min()
    is_local_min = (low <= rolling_min_low_prev).astype(float)

    vol_ma_prev = volume.shift(1).rolling(window=lookback, min_periods=lookback).mean()
    vol_vs_ma = volume / vol_ma_prev

    center_sma = close.rolling(window=lookback, min_periods=lookback).mean()

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["atr"] = atr
    out["range_vs_atr"] = range_vs_atr
    out["close_pos_in_range"] = close_pos_in_range
    out["rolling_min_low_prev"] = rolling_min_low_prev
    out["is_local_min"] = is_local_min
    out["vol_ma_prev"] = vol_ma_prev
    out["vol_vs_ma"] = vol_vs_ma
    out["center_sma"] = center_sma
    return out


def generate_signals(df, lookback, rango_mult, wick_ratio, vol_mult, atr_window):
    ind = indicators(df, lookback, rango_mult, wick_ratio, vol_mult, atr_window)

    cond_range = ind["range_vs_atr"] > rango_mult
    cond_wick = ind["close_pos_in_range"] > wick_ratio
    cond_local_min = ind["is_local_min"] > 0.5
    cond_vol = ind["vol_vs_ma"] > vol_mult

    entries = cond_range & cond_wick & cond_local_min & cond_vol
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"]
    low = df["low"]
    center_sma = ind["center_sma"]

    entry_idx_positions = np.flatnonzero(entries.to_numpy())
    max_hold = 6

    for pos in entry_idx_positions:
        entry_low = low.iloc[pos]
        end_pos = min(pos + max_hold, n - 1)
        exit_pos = None
        for j in range(pos + 1, end_pos + 1):
            c = close.iloc[j]
            if pd.notna(center_sma.iloc[j]) and c > center_sma.iloc[j]:
                exit_pos = j
                break
            if c < entry_low:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = end_pos
        exits.iloc[exit_pos] = True

    return entries, exits