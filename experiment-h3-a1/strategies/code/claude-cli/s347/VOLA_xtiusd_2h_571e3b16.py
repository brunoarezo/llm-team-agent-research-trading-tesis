import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_fast": (3, 10, "int"),
    "atr_slow": (15, 50, "int"),
    "squeeze_ratio": (0.4, 0.9, "float"),
    "breakout_lookback": (10, 40, "int"),
    "tick_mult": (1.0, 2.5, "float"),
}


def _atr(df, period):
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
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, atr_fast, atr_slow, squeeze_ratio, breakout_lookback, tick_mult):
    close = df["close"]
    volume = df["volume"]

    atr_fast_val = _atr(df, atr_fast)
    atr_slow_val = _atr(df, atr_slow)
    squeeze_threshold = squeeze_ratio * atr_slow_val
    is_squeeze = atr_fast_val < squeeze_threshold

    # Máximo/mínimo de las últimas breakout_lookback barras, EXCLUYENDO la actual
    rolling_high = close.shift(1).rolling(breakout_lookback, min_periods=breakout_lookback).max()
    rolling_low = close.shift(1).rolling(breakout_lookback, min_periods=breakout_lookback).min()

    breakout_up = close > rolling_high

    avg_volume = volume.shift(1).rolling(atr_slow, min_periods=atr_slow).mean()
    volume_threshold = tick_mult * avg_volume
    high_participation = volume > volume_threshold

    out = pd.DataFrame(index=df.index)
    out["atr_fast"] = atr_fast_val
    out["atr_slow"] = atr_slow_val
    out["squeeze_threshold"] = squeeze_threshold
    out["is_squeeze"] = is_squeeze.astype(float)
    out["rolling_high"] = rolling_high
    out["rolling_low"] = rolling_low
    out["breakout_up"] = breakout_up.astype(float)
    out["avg_volume"] = avg_volume
    out["volume_threshold"] = volume_threshold
    out["high_participation"] = high_participation.astype(float)

    return out


def generate_signals(df, atr_fast, atr_slow, squeeze_ratio, breakout_lookback, tick_mult):
    ind = indicators(df, atr_fast, atr_slow, squeeze_ratio, breakout_lookback, tick_mult)

    # La compresión debe ser el ESTADO DE PARTIDA: se exige en la barra previa
    # a la ruptura (no en la barra de ruptura, donde el ATR ya puede haberse
    # expandido por el propio movimiento). Esto evita que las dos condiciones
    # se contradigan entre sí.
    was_squeezed = ind["is_squeeze"].shift(1).fillna(0).astype(bool)

    breakout_up = ind["breakout_up"].fillna(0).astype(bool)
    high_participation = ind["high_participation"].fillna(0).astype(bool)

    entries = was_squeezed & breakout_up & high_participation
    entries = entries.fillna(False)

    close = df["close"]
    stop_trail = close < ind["rolling_low"]
    squeeze_again = ind["is_squeeze"].fillna(0).astype(bool)

    exits = (stop_trail | squeeze_again).fillna(False)

    return entries, exits