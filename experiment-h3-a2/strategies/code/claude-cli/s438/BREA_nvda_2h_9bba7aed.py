import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "compression_lookback": (10, 50, "int"),
    "max_range_ratio": (0.3, 1.5, "float"),
    "buffer_atr": (0.0, 0.5, "float"),
    "atr_stop_mult": (0.5, 2.5, "float"),
    "atr_target_mult": (0.5, 4.0, "float"),
}


def _first_bar_mask(index):
    """True en la primera barra de cada día (detectable al cerrar esa barra,
    porque es la primera con una fecha nueva respecto a la barra anterior)."""
    dates = pd.Series(pd.to_datetime(index).date, index=index)
    mask = dates != dates.shift(1)
    mask.iloc[0] = True
    return mask, dates


def indicators(df, compression_lookback, max_range_ratio, buffer_atr, atr_stop_mult, atr_target_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # ATR close-to-close, usando solo barras PREVIAS a la actual (sin lookahead).
    tr_cc = close.diff().abs()
    atr_raw = tr_cc.rolling(compression_lookback, min_periods=compression_lookback).mean()
    atr_prev = atr_raw.shift(1)

    is_first, dates = _first_bar_mask(df.index)

    # Valores de la primera barra del día, propagados (ffill) hacia el resto
    # de barras del mismo día. Todo lo que se propaga fue fijado al cierre
    # de la primera barra, por lo tanto es causal.
    first_high = high.where(is_first)
    first_low = low.where(is_first)
    first_atr = atr_prev.where(is_first)

    H1_day = first_high.groupby(dates).ffill()
    L1_day = first_low.groupby(dates).ffill()
    ATR1_day = first_atr.groupby(dates).ffill()

    range1_day = H1_day - L1_day
    compressed_day = (range1_day <= (max_range_ratio * ATR1_day)).astype(float)
    entry_level = H1_day + buffer_atr * ATR1_day

    out = pd.DataFrame(index=df.index)
    out["atr_prev"] = atr_prev
    out["is_first_bar"] = is_first.astype(float)
    out["H1_day"] = H1_day
    out["L1_day"] = L1_day
    out["range1_day"] = range1_day
    out["ATR1_day"] = ATR1_day
    out["compressed_day"] = compressed_day
    out["entry_level"] = entry_level
    out["target_mult_level"] = atr_target_mult * ATR1_day
    out["stop_mult_level"] = atr_stop_mult * ATR1_day
    return out


def generate_signals(df, compression_lookback, max_range_ratio, buffer_atr, atr_stop_mult, atr_target_mult):
    ind = indicators(df, compression_lookback, max_range_ratio, buffer_atr, atr_stop_mult, atr_target_mult)

    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    is_first = ind["is_first_bar"].values.astype(bool)
    compressed = ind["compressed_day"].values
    entry_level = ind["entry_level"].values
    atr1 = ind["ATR1_day"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entered_today = False
    target_px = np.nan
    stop_px = np.nan

    for i in range(n):
        if is_first[i]:
            entered_today = False

        if in_position:
            # Evaluación del bracket por cierre/high/low de la barra, nunca
            # dentro del hueco: si la apertura ya perforó el nivel, se toma
            # el primer precio disponible de esta barra (deslizamiento).
            hit_stop = (low[i] <= stop_px) or (close[i] <= stop_px)
            hit_target = (high[i] >= target_px) or (close[i] >= target_px)
            if hit_stop or hit_target:
                exits[i] = True
                in_position = False
                target_px = np.nan
                stop_px = np.nan
            continue

        if is_first[i]:
            # No se opera sobre la propia barra de apertura.
            continue

        if entered_today:
            continue

        if not compressed[i] or np.isnan(entry_level[i]) or np.isnan(atr1[i]):
            continue

        if close[i] > entry_level[i]:
            entries[i] = True
            in_position = True
            entered_today = True
            a = atr1[i]
            target_px = close[i] + atr_target_mult * a
            stop_px = close[i] - atr_stop_mult * a

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits