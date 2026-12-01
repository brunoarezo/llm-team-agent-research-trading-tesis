import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_apertura": (5, 9, "int"),
    "prev_n": (3, 12, "int"),
    "mult_vol": (1.0, 3.0, "float"),
    "hora_salida": (13, 20, "int"),
    "vol_lookback": (20, 90, "int"),
}


def _session_median_vol(volume, hour_of_day, vol_lookback):
    # Mediana del volumen de tics de la MISMA hora del día, usando solo
    # observaciones pasadas de esa hora (sin la barra actual).
    grp = volume.groupby(hour_of_day)
    min_p = max(5, vol_lookback // 3)
    med = grp.transform(
        lambda s: s.shift(1).rolling(window=vol_lookback, min_periods=min_p).median()
    )
    return med


def indicators(df, hora_apertura, prev_n, mult_vol, hora_salida, vol_lookback):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    hour_of_day = df.index.hour
    day = df.index.normalize() if hasattr(df.index, "normalize") else pd.Series(df.index).dt.normalize().values

    is_open_bar = pd.Series(hour_of_day == hora_apertura, index=df.index)

    # Máximo de las prev_n barras nocturnas anteriores (solo pasado).
    prior_high = high.shift(1).rolling(window=prev_n, min_periods=prev_n).max()

    # Desplazamiento alcista: cierre por encima de la apertura y del
    # máximo nocturno previo.
    close_open_diff = close - open_
    disp_above_prior_high = close - prior_high

    # Mediana de volumen de tics para esa misma hora en las últimas
    # vol_lookback sesiones, y ratio frente al volumen de la barra actual.
    median_vol_hour = _session_median_vol(volume, hour_of_day, vol_lookback)
    vol_ratio = volume / median_vol_hour

    # Señal cruda en la barra de apertura de Londres (aún no ejecutable).
    bullish_disp = (close > open_) & (close > prior_high)
    raw_signal = is_open_bar & bullish_disp & (vol_ratio > mult_vol)

    # Mínimo de la barra de señal, propagado hacia adelante SOLO dentro
    # del mismo día (para el stop y para saber si hay posición activa).
    signal_low = low.where(raw_signal)
    signal_low_ffill = signal_low.groupby(day).ffill()

    out = pd.DataFrame(index=df.index)
    out["prior_high"] = prior_high
    out["close_open_diff"] = close_open_diff
    out["disp_above_prior_high"] = disp_above_prior_high
    out["vol_ratio"] = vol_ratio
    out["is_open_bar"] = is_open_bar.astype(float)
    out["raw_signal"] = raw_signal.astype(float)
    out["signal_low"] = signal_low_ffill
    out["hour_of_day"] = pd.Series(hour_of_day, index=df.index).astype(float)

    return out


def generate_signals(df, hora_apertura, prev_n, mult_vol, hora_salida, vol_lookback):
    ind = indicators(df, hora_apertura, prev_n, mult_vol, hora_salida, vol_lookback)

    raw_signal = ind["raw_signal"].astype(bool)

    # Entrada en la barra SIGUIENTE a la barra de apertura de Londres
    # (que ya está cerrada cuando se genera la señal).
    entries = raw_signal.shift(1).fillna(False).astype(bool)

    low = df["low"]
    hour_of_day = df.index.hour
    signal_low_ffill = ind["signal_low"]

    has_active_signal = signal_low_ffill.notna()

    # Salida por hora de fin de sesión de Londres.
    exit_by_time = pd.Series(hour_of_day == hora_salida, index=df.index)

    # Salida anticipada si el precio cae por debajo del mínimo de la
    # barra de señal (usando el valor ya conocido, propagado del pasado).
    exit_by_stop = low < signal_low_ffill

    exits = (exit_by_time | exit_by_stop) & has_active_signal

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits