import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (8, 16, "int"),        # hora (índice) de inicio del tramo de solapamiento Londres-NY
    "ventana_n": (2, 6, "int"),        # duración del tramo, en horas
    "umbral_ret": (0.0001, 0.0010, "float"),  # umbral del retorno open->close de la barra de señal
    "ma_n": (5, 30, "int"),            # periodo de la media móvil de alineación de tendencia
}


def _window_hours(hora_ini, ventana_n):
    hora_ini_i = int(round(hora_ini))
    ventana_n_i = int(round(ventana_n))
    return [(hora_ini_i + i) % 24 for i in range(ventana_n_i)]


def indicators(df, hora_ini, ventana_n, umbral_ret, ma_n):
    close = df["close"]
    open_ = df["open"]
    ma_n_i = int(round(ma_n))

    # Retorno apertura->cierre de cada barra ya cerrada (causal, sin fuga de futuro)
    ret_apertura = close / open_ - 1.0

    # Media móvil causal (solo barras pasadas y la actual)
    ma = close.rolling(ma_n_i, min_periods=ma_n_i).mean()

    hour = df.index.hour
    minute = df.index.minute

    window_hours = _window_hours(hora_ini, ventana_n)
    in_window = pd.Series(hour, index=df.index).isin(window_hours)

    # Primera barra del tramo: hora == hora_ini y minuto == 0 (barra de las :00 de esa hora)
    is_signal_bar = (hour == window_hours[0]) & (minute == 0)

    out = pd.DataFrame(index=df.index)
    out["ret_apertura"] = ret_apertura
    out["ma"] = ma
    out["close_vs_ma"] = close - ma
    out["in_window"] = in_window.astype(int)
    out["is_signal_bar"] = is_signal_bar.astype(int)
    return out


def generate_signals(df, hora_ini, ventana_n, umbral_ret, ma_n):
    ind = indicators(df, hora_ini, ventana_n, umbral_ret, ma_n)

    close = df["close"]
    low = df["low"]
    hour = df.index.hour
    minute = df.index.minute

    window_hours = _window_hours(hora_ini, ventana_n)
    last_hour = window_hours[-1]

    in_window = pd.Series(hour, index=df.index).isin(window_hours)
    # Última barra del tramo (barra de las :30 de la última hora de la ventana) -> salida por reloj
    last_bar_of_window = (hour == last_hour) & (minute == 30)

    is_signal_bar = ind["is_signal_bar"] == 1
    ret_apertura = ind["ret_apertura"]
    ma = ind["ma"]

    # Condición de señal sobre la barra ya cerrada (primera del tramo)
    signal_mask = is_signal_bar & (ret_apertura > umbral_ret) & (close > ma)
    signal_mask = signal_mask.fillna(False)

    # Entrada en la apertura de la barra siguiente a la señal (causal: usa solo el pasado)
    entries = signal_mask.shift(1).fillna(False).astype(bool)

    # Low de la barra de señal, propagado hacia adelante solo dentro del mismo día (causal)
    signal_low = low.where(signal_mask)
    day = df.index.normalize()
    entry_reference_low = signal_low.groupby(day).ffill()

    # Salida anticipada si el precio cae por debajo del low de la barra de señal
    stop_exit = in_window & entry_reference_low.notna() & (low < entry_reference_low)

    exits = (last_bar_of_window | stop_exit).fillna(False).astype(bool)

    return entries, exits