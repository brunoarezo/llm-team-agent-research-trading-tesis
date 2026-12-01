import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (6, 11, "int"),
    "excluded_dow": (0, 4, "int"),
    "ma_trend": (20, 100, "int"),
    "tr_mult": (1.2, 3.0, "float"),
    "hold_bars": (2, 8, "int"),
}


def indicators(df, entry_hour, excluded_dow, ma_trend, tr_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma_trend = close.rolling(ma_trend).mean()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    sma_tr = tr.rolling(50).mean()

    hour = df.index.hour
    dow = df.index.dayofweek

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["true_range"] = tr
    out["sma_tr50"] = sma_tr
    out["hour"] = hour
    out["dayofweek"] = dow
    return out


def generate_signals(df, entry_hour, excluded_dow, ma_trend, tr_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma_trend = close.rolling(ma_trend).mean()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    sma_tr = tr.rolling(50).mean()

    hour = pd.Series(df.index.hour, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)

    # Condiciones evaluadas sobre la barra previa cerrada (sin mirar el futuro)
    prev_sma_trend = sma_trend.shift(1)
    prev_close_val = close.shift(1)
    prev_tr = tr.shift(1)
    prev_sma_tr = sma_tr.shift(1)

    trend_ok = prev_close_val > prev_sma_trend
    range_ok = prev_tr < (tr_mult * prev_sma_tr)
    dow_ok = dow != excluded_dow
    hour_ok = hour == entry_hour

    entries = (hour_ok & dow_ok & trend_ok & range_ok).fillna(False)

    # Salida programada: hold_bars barras después de la entrada
    exit_scheduled = entries.shift(hold_bars).fillna(False)

    # Salida de protección: ruptura de la tendencia de carry mientras hay posición
    protective_exit = (close < sma_trend).fillna(False)

    exits = (exit_scheduled | protective_exit).astype(bool)

    entries = entries.astype(bool)

    return entries, exits