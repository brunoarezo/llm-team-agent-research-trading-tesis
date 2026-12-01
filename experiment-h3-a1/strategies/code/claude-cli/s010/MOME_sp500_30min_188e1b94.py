import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mom_lookback": (5, 30, "int"),
    "range_lookback": (5, 30, "int"),
    "range_threshold": (0.4, 0.9, "float"),
    "vol_lookback": (15, 80, "int"),
    "exit_sma_lookback": (5, 30, "int"),
}

# Sesión de contado EE. UU. en UTC (barra = hora de apertura de la barra)
_SESSION_START_MIN = 14 * 60 + 30   # 14:30 UTC
_SESSION_END_MIN = 21 * 60          # 21:00 UTC (límite superior, exclusivo)


def _session_masks(index):
    minutes = index.hour * 60 + index.minute
    in_session = (minutes >= _SESSION_START_MIN) & (minutes < _SESSION_END_MIN)
    first_of_session = in_session & (minutes == _SESSION_START_MIN)
    last_bar_minute = _SESSION_END_MIN - 30
    last_of_session = in_session & (minutes == last_bar_minute)
    return in_session, first_of_session, last_of_session


def indicators(df, mom_lookback, range_lookback, range_threshold, vol_lookback, exit_sma_lookback):
    mom_lookback = int(mom_lookback)
    range_lookback = int(range_lookback)
    vol_lookback = int(vol_lookback)
    exit_sma_lookback = int(exit_sma_lookback)

    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Momentum: desplazamiento por número de barras (no por tiempo -> evita NullFrequencyError)
    momentum = close - close.shift(mom_lookback)

    # Posición del cierre dentro del rango de las últimas N barras (incluye la actual)
    range_high = high.rolling(range_lookback).max()
    range_low = low.rolling(range_lookback).min()
    range_width = range_high - range_low
    range_pos = (close - range_low) / range_width.replace(0.0, np.nan)

    # Mediana de volumen de las últimas vol_lookback barras YA CERRADAS (excluye la barra actual)
    vol_median_prev = volume.shift(1).rolling(vol_lookback).median()

    # SMA de salida
    sma_exit = close.rolling(exit_sma_lookback).mean()

    in_session, first_of_session, last_of_session = _session_masks(df.index)

    out = pd.DataFrame(index=df.index)
    out["momentum"] = momentum
    out["range_high"] = range_high
    out["range_low"] = range_low
    out["range_pos"] = range_pos
    out["vol_median_prev"] = vol_median_prev
    out["sma_exit"] = sma_exit
    out["in_session"] = in_session
    out["first_of_session"] = first_of_session
    out["last_of_session"] = last_of_session
    return out


def generate_signals(df, mom_lookback, range_lookback, range_threshold, vol_lookback, exit_sma_lookback):
    ind = indicators(df, mom_lookback, range_lookback, range_threshold, vol_lookback, exit_sma_lookback)
    close = df["close"]
    volume = df["volume"]

    mom_cond = ind["momentum"] > 0
    range_cond = ind["range_pos"] > range_threshold
    vol_cond = volume > ind["vol_median_prev"]

    entries = (
        mom_cond
        & range_cond
        & vol_cond
        & ind["in_session"]
        & (~ind["first_of_session"])
    )
    entries = entries.fillna(False).astype(bool)

    exit_ma_cond = close < ind["sma_exit"]
    exits = (exit_ma_cond.fillna(False) | ind["last_of_session"]).astype(bool)

    return entries, exits