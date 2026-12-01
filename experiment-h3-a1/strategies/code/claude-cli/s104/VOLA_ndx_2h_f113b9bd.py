import pandas as pd
import numpy as np

PARAM_SPACE = {
    "squeeze_n": (10, 70, "int"),
    "squeeze_q": (0.05, 0.50, "float"),
    "range_mult": (1.0, 3.0, "float"),
    "hold_bars": (5, 40, "int"),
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


def indicators(df, squeeze_n, squeeze_q, range_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Rango de compresión medido en las 'squeeze_n' barras PREVIAS a la actual
    # (shift(1) evita incluir la barra en curso en su propio rango histórico).
    hist_high = high.rolling(squeeze_n).max().shift(1)
    hist_low = low.rolling(squeeze_n).min().shift(1)
    hist_range = hist_high - hist_low

    # Umbral de compresión: percentil squeeze_q del propio rango histórico
    # sobre sus últimas 200 observaciones (ventana causal, termina en t).
    squeeze_threshold = hist_range.rolling(200).quantile(squeeze_q)
    is_squeeze = hist_range <= squeeze_threshold

    # Rango verdadero y ATR(14) causales.
    true_range = _true_range(df)
    atr = true_range.rolling(14).mean()

    breakout_close = close > hist_high
    range_expansion = true_range > (range_mult * atr)

    midpoint = (hist_high + hist_low) / 2.0

    out = pd.DataFrame(
        {
            "hist_high": hist_high,
            "hist_low": hist_low,
            "hist_range": hist_range,
            "squeeze_threshold": squeeze_threshold,
            "is_squeeze": is_squeeze.astype(float),
            "true_range": true_range,
            "atr": atr,
            "range_expansion": range_expansion.astype(float),
            "breakout_close": breakout_close.astype(float),
            "midpoint": midpoint,
        },
        index=df.index,
    )
    return out


def generate_signals(df, squeeze_n, squeeze_q, range_mult, hold_bars):
    ind = indicators(df, squeeze_n, squeeze_q, range_mult, hold_bars)
    close = df["close"]

    entries = (
        ind["is_squeeze"].astype(bool)
        & ind["breakout_close"].astype(bool)
        & ind["range_expansion"].astype(bool)
    ).fillna(False)

    # Salida por tiempo: hold_bars barras después de cada entrada.
    exit_time = entries.shift(hold_bars, fill_value=False)

    # Salida anticipada: el cierre cae por debajo del punto medio del rango
    # de compresión vigente en la entrada (se mantiene fijo hasta la
    # siguiente entrada mediante forward-fill causal).
    entry_mid = ind["midpoint"].where(entries)
    active_mid = entry_mid.ffill()
    exit_mid = (close < active_mid).fillna(False)

    exits = (exit_time | exit_mid).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits