import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "dev_mult": (0.5, 3.0, "float"),
    "tendencia_n": (10, 100, "int"),
    "hold_bars": (2, 12, "int"),
    "stop_atr": (0.2, 2.0, "float"),
}


def indicators(df, atr_n, dev_mult, tendencia_n, hold_bars, stop_atr):
    # Constantes estructurales de la sesión (no optimizables): 00:00 marca el
    # inicio de la sesión asiática (apertura de Tokio en horario UTC habitual)
    # y 06:00 el corte hacia la liquidez europea.
    HORA_INI = 0
    HORA_CORTE = 6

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
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    ma_trend = close.rolling(tendencia_n, min_periods=tendencia_n).mean()

    date = df.index.normalize()
    hour = df.index.hour

    is_ini = hour == HORA_INI
    is_corte = hour == HORA_CORTE

    # Close de referencia (inicio de sesión asiática): disponible desde esa
    # misma barra en adelante, dentro del mismo día -> causal.
    asian_ref_close = close.where(is_ini).groupby(date).ffill()

    # Close de corte (fin de sesión asiática): solo se conoce a partir de esa
    # barra, se propaga hacia adelante dentro del mismo día -> causal.
    asian_cutoff_close = close.where(is_corte).groupby(date).ffill()

    # Mínimo acumulado del día (causal: usa solo barras ya vistas) evaluado
    # en la barra de corte y propagado desde ahí.
    day_running_low = low.groupby(date).cummin()
    asian_session_low = day_running_low.where(is_corte).groupby(date).ffill()

    atr_cutoff = atr.where(is_corte).groupby(date).ffill()

    d = (asian_cutoff_close - asian_ref_close) / atr_cutoff.replace(0, np.nan)

    stop_level = asian_session_low - stop_atr * atr_cutoff

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ma_trend"] = ma_trend
    out["asian_ref_close"] = asian_ref_close
    out["asian_cutoff_close"] = asian_cutoff_close
    out["asian_session_low"] = asian_session_low
    out["d"] = d
    out["stop_level"] = stop_level
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, atr_n, dev_mult, tendencia_n, hold_bars, stop_atr):
    ind = indicators(df, atr_n, dev_mult, tendencia_n, hold_bars, stop_atr)

    HORA_CORTE = 6
    hour = df.index.hour
    date = df.index.normalize()
    is_corte = hour == HORA_CORTE

    close = df["close"]
    low = df["low"]

    d = ind["d"]
    ma_trend = ind["ma_trend"]

    regime_ok = (close >= ma_trend) & ma_trend.notna()
    raw_entry = is_corte & d.notna() & (d <= -dev_mult) & regime_ok

    entries = raw_entry.fillna(False).astype(bool)

    # Objetivo (recuperar el close de referencia) y stop del día, conocidos
    # en la barra de entrada y propagados hacia adelante solo dentro del día.
    target = ind["asian_ref_close"].where(entries).groupby(date).ffill()
    stop_level = ind["stop_level"].where(entries).groupby(date).ffill()

    pos = pd.Series(np.arange(len(df)), index=df.index)
    entry_pos = pos.where(entries).groupby(date).ffill()
    bars_since_entry = pos - entry_pos

    has_open_signal = entry_pos.notna()

    hit_target = has_open_signal & target.notna() & (close >= target)
    hit_stop = has_open_signal & stop_level.notna() & (low <= stop_level)
    hit_hold = has_open_signal & (bars_since_entry >= hold_bars)

    exits = (hit_target | hit_stop | hit_hold).fillna(False).astype(bool)

    return entries, exits