import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_mult": (1.0, 4.0, "float"),
    "vol_avg_len": (10, 40, "int"),
    "trend_ma": (50, 150, "int"),
    "take_lookback": (3, 30, "int"),
}


def _session_date(df):
    return pd.Series(df.index.date, index=df.index)


def _first_last_bar_flags(df):
    """
    Identifica la primera y última barra de la sesión usando ÚNICAMENTE
    la marca de tiempo propia de cada barra (hora del día), nunca mirando
    filas futuras. Para un ETF que cotiza 9:30-16:00 con barras de 1h,
    las 7 barras de la sesión arrancan en las horas 9,10,11,12,13,14,15:
    la hora 9 es la primera barra y la hora 15 es la última. Esto es
    información estructural conocida de antemano (el calendario de la
    sesión), no un dato de precio futuro.
    """
    hour = df.index.hour
    is_first_bar = pd.Series(hour == hour.min(), index=df.index)
    is_last_bar = pd.Series(hour == hour.max(), index=df.index)
    return is_first_bar, is_last_bar


def indicators(df, vol_mult, vol_avg_len, trend_ma, take_lookback):
    session_date = _session_date(df)
    is_first_bar, is_last_bar = _first_last_bar_flags(df)

    # Mínimo de la sesión en curso, acumulado SOLO hasta la barra anterior
    # (shift(1) dentro de cada sesión => dato ya cerrado, nunca futuro).
    session_low_prior = (
        df["low"].groupby(session_date).apply(lambda s: s.shift(1).cummin())
    )
    session_low_prior.index = df.index

    # Media de volumen de las últimas vol_avg_len barras, excluyendo la
    # barra actual (shift(1) antes del rolling).
    vol_avg = df["volume"].shift(1).rolling(vol_avg_len).mean()
    vol_ratio = df["volume"] / vol_avg

    # Posición del cierre dentro del rango de la barra (0 = low, 1 = high).
    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos_in_range = (df["close"] - df["low"]) / bar_range

    # Cierre de la SESIÓN PREVIA (no de la barra previa) y su media móvil.
    # Se construye con cierres diarios y se desplaza una sesión completa,
    # por lo que para cualquier barra del día D solo usa información ya
    # conocida al cerrar el día D-1.
    daily_close = df["close"].groupby(session_date).last()
    prev_session_close_daily = daily_close.shift(1)
    prev_session_ma_daily = daily_close.shift(1).rolling(trend_ma).mean()

    prev_session_close = session_date.map(prev_session_close_daily)
    prev_session_ma = session_date.map(prev_session_ma_daily)

    # Máximo de las take_lookback barras previas (excluyendo la actual).
    roll_max_high_prior = df["high"].shift(1).rolling(take_lookback).max()

    out = pd.DataFrame(
        {
            "is_first_bar": is_first_bar.astype(float),
            "is_last_bar": is_last_bar.astype(float),
            "session_low_prior": session_low_prior,
            "vol_avg": vol_avg,
            "vol_ratio": vol_ratio,
            "close_pos_in_range": close_pos_in_range,
            "prev_session_close": prev_session_close,
            "prev_session_ma": prev_session_ma,
            "roll_max_high_prior": roll_max_high_prior,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_mult, vol_avg_len, trend_ma, take_lookback):
    ind = indicators(df, vol_mult, vol_avg_len, trend_ma, take_lookback)
    session_date = _session_date(df)

    is_first_bar = ind["is_first_bar"] > 0.5
    is_last_bar = ind["is_last_bar"] > 0.5

    sweep_low = df["low"] < ind["session_low_prior"]
    vol_spike = ind["vol_ratio"] > vol_mult
    close_upper_half = ind["close_pos_in_range"] > 0.5
    trend_filter = ind["prev_session_close"] > ind["prev_session_ma"]

    not_edge_bar = (~is_first_bar) & (~is_last_bar)

    signal_bar = (
        not_edge_bar
        & sweep_low.fillna(False)
        & vol_spike.fillna(False)
        & close_upper_half.fillna(False)
        & trend_filter.fillna(False)
    )

    # La señal se confirma con la barra ya cerrada; la entrada ocurre en la
    # apertura de la barra SIGUIENTE (shift hacia adelante = usar info
    # pasada para actuar en el presente, no al revés).
    entries = signal_bar.shift(1).fillna(False)

    # Nivel de stop lógico: el low de la barra de señal, propagado hacia
    # adelante (ffill, nunca bfill) solo dentro de la misma sesión, a partir
    # de la barra de entrada.
    signal_low_at_entry = pd.Series(
        np.where(entries, df["low"].shift(1), np.nan), index=df.index
    )
    stop_level = signal_low_at_entry.groupby(session_date).ffill()
    stop_exit = df["close"] < stop_level

    # Take-profit: el cierre supera el máximo de las take_lookback barras
    # previas (ya cerradas).
    take_exit = df["close"] > ind["roll_max_high_prior"]

    # Cierre forzado en la última barra de la sesión (sin exposición
    # overnight), más las dos salidas anticipadas.
    exits = (is_last_bar | take_exit.fillna(False) | stop_exit.fillna(False))

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits