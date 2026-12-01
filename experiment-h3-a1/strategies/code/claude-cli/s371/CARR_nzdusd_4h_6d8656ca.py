import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (80, 250, "int"),
    "ma_fast": (10, 40, "int"),
    "atr_mult": (0.3, 2.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, ma_long, ma_fast, atr_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_long = close.rolling(ma_long).mean()
    ema_fast = close.ewm(span=ma_fast, adjust=False).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    rolling_low_long = low.rolling(ma_long).min()

    dist_to_fast = (close - ema_fast) / atr
    stop_level = sma_long - atr_mult * atr

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma_long
    out["ema_fast"] = ema_fast
    out["atr"] = atr
    out["rolling_low_long"] = rolling_low_long
    out["dist_to_fast_atr"] = dist_to_fast
    out["stop_level"] = stop_level
    return out


def generate_signals(df, ma_long, ma_fast, atr_mult, hold_max):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, ma_long, ma_fast, atr_mult, hold_max)

    sma_long = ind["sma_long"]
    ema_fast = ind["ema_fast"]
    atr = ind["atr"]
    rolling_low_long = ind["rolling_low_long"]
    stop_level = ind["stop_level"]

    # Usar solo info cerrada: comparamos con la barra previa de los indicadores
    # estructurales (tendencia y soporte), pero el precio de la barra actual
    # define el retroceso/ruptura, que es la condición de la barra en curso.
    prev_sma_long = sma_long.shift(1)
    prev_ema_fast = ema_fast.shift(1)
    prev_atr = atr.shift(1)
    prev_rolling_low_long = rolling_low_long.shift(1)
    prev_stop_level = stop_level.shift(1)

    trend_up = close > prev_sma_long
    pullback_shallow = (prev_ema_fast - close) > (atr_mult * prev_atr)
    no_breakdown = low > (prev_rolling_low_long * 1.0)

    entries = trend_up & pullback_shallow & no_breakdown
    entries = entries.fillna(False)

    exit_cross_up = close > prev_ema_fast
    exit_stop = close < prev_stop_level

    exits = (exit_cross_up | exit_stop).fillna(False)

    # Salida por tiempo: hold_max barras desde la última entrada verdadera,
    # calculada solo con información pasada/presente (sin look-ahead).
    entry_idx = pd.Series(np.where(entries.values, np.arange(len(df)), np.nan),
                           index=df.index).ffill()
    bars_since_entry = pd.Series(np.arange(len(df)), index=df.index) - entry_idx
    exit_time = (bars_since_entry >= hold_max) & entry_idx.notna()

    exits = (exits | exit_time).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits